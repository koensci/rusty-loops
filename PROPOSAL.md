# Proposal (v3.2 — Design Freeze, Ready for Phase 0 Implementation): `rusty-loops` — Biophysical Deconvolution of Ultra-High-Resolution Chromatin Loops, Stripes, and Microcompartments in Rust

**Internal Project Name:** `rusty-loops` (separate repository/crate from `rusty-hiccups`, reusing `rusty-hiccups-core` primitives where appropriate)  
**Target Regime:** 200 bp – 5 kb Micro-C, Region-Capture Micro-C (RCMC), and ultra-deep intact Hi-C  
**Architecture Strategy:** Two-step pure-Rust ecosystem (`#![forbid(unsafe_code)]`, CPU-only, deterministic `rayon` parallelism):
- **Step 0 (COMPLETE — Shipped in `rusty-hiccups` v0.0.1):** Pure-Rust, zero-dense-matrix implementation of standard 4-kernel HiCCUPS / `cooltools dots` (`Donut`, `Lower-Left`, 3-bin `Horizontal`, 3-bin `Vertical`, double-double rolling 2D summed-area tables, exact incomplete-gamma `poisson_sf`, streaming histogram $\lambda$-chunked BH-FDR, bounded centroid clustering) directly on `.mcool`/`.cool` and `.pairs`/`.pairs.gz`.
  - *Verified Step 0 Benchmarks (Apple Silicon, `-t 8`):* Exact $r = 1.000000000000$ expected-background parity and `0.921` Jaccard vs. `cooltools dots` on HFF 10 kb `chr2` (`14.7×` faster); `37.7×` faster on HFF 1 kb `chr2`; whole-genome 1.68B-contact ENCODE A673 completed in **`13.05 s / 1.53 GB`** (10 kb), **`18.71 s / 2.58 GB`** (5 kb, `16.3×` faster than `cooltools` with `34,410` exact pixel matches), **`28.44 s / 3.59 GB`** (1 kb, `chr1` in `3.03 s`, whereas `cooltools` failed after `786.5 s` in pass 1 on $\lambda > 8192$), and **`33.22 s / 3.70 GB`** (500 bp).
- **Step 1 (THIS PROPOSAL — `rusty-loops`, Biophysical v3.2):** Standalone multigrid, chromosome-streaming raw-count Negative-Binomial mechanistic deconvolution tool built on the same sparse banded CSR slab architecture (`rusty-hiccups-core`).

> [!NOTE]
> **Audit History (v2.1 → v3.0 → v3.1 → v3.2 Design Freeze):**
> - **v3.0 (Post-Step-0 Upgrades):** Directional barrier polarity $(\tau^{\leftarrow}, \tau^{\rightarrow})$, sparse Rouse-bridge OMP + conditional LRT BH-FDR, exact `< 5 kb` oligonucleosome diagonals + A/B shoulder $\Delta P_1(s)$, 1-bin spike & SV guardrails, and `5 kb → 1 kb / 500 bp` multigrid chromosome streaming (`~1.5–3.5 min`, `< 4 GB`).
> - **v3.1 (Round-1 Audit):** Barrier-arrest + one-sided stripe coupling in $f_{ab}^{\text{ext}}$, windowed Prony `Dd` adjoint, full-$M_{\text{eff}}$ + small-count LRT calibration, post-1D-barrier non-TAD SV geometry, zero-mean $\Delta P_1$ gauge, summit-normalized PSF at $s_{\text{ref}} = 5\text{ kb}$ with empirical $\alpha_{\text{PSF}} \in [1.0, 1.5]$, and exact interior stripe indexing $T_j - T_i$.
> - **v3.2 (Round-2 Audit Freeze):** (1) Exact asymmetric $\Delta P_1$ cross-pairing in 2-pass `~4 MB` `enter[k]`/`leave[k]` + `Dd` accumulation (`G[N-1] == 0` invariant, $\omega_r \ge 0.2/W_{\max}$, dropping $O(W_{\max}^2)$ checkpoints); (2) fine-grid $\phi(s,\mu)$ re-estimation, fine-grid 1D barrier/stripe birth score scan for `15–40 kb` micro-stripes, and `d < d_ignore` exclusion from $v_i$ Sinkhorn updates; (3) strict 3-stage coarse initialization (compartments → barriers → stripes); (4) resolution-invariant $M_{\text{eff}}$ over $d_{\min} \times d_{\min}$ physical PSF cells + exact Lugannani–Rice NB-sum saddlepoint for $\sum\mu^{(0)} < 15$; (5) unambiguous deviance-split halo spike rule ($\Delta\ell_{\text{halo}} < 0.1\,\Lambda_{ab}$); (6) standardized `f32` CSR counts.

---

## 1. Focused Scope & Physical Failure Modes of Image-Filter Callers

Ultra-high-resolution MNase 3D genomics (**Micro-C**, **RCMC**) resolves chromatin contacts down to 200 bp – 2 kb, exposing dense, short-range (3–100 kb) **enhancer–promoter (E–P) microcompartments** nested inside CTCF/cohesin structural loops and architectural stripes. Empirical Step 0 benchmarking across `10 kb → 200 bp` confirmed five physical failure modes inherent to local image-filter callers (`HiCCUPS`, `cooltools dots`, `Mustache`, `Chromosight`):

1. **Sub-kb pixel starvation vs. multi-kb polymer PSF:** A physical tether spreads contact flux across a ~1–3 kb 2D polymer point-spread function (persistence length $l_p \approx 1\text{–}2\text{ kb}$, capture radius $R_c \approx 50\text{–}100\text{ nm}$, anchor jitter). Single-pixel Poisson tests lose $(\sigma_{\text{PSF}} / \Delta x)^2$ sensitivity at 200–500 bp (`43,648` calls at 1 kb → `22,607` at 500 bp → `1,730` at 200 bp on A673).
2. **1-bin technical spikes passing as singletons:** Polymer continuity forbids pulling $(a, b)$ together without pulling $(a \pm 1, b \pm 1)$ closer, yet 1-bin mapping/ligation spikes with zero flanking polymer halo pass single-pixel FDR.
3. **Clustered E–P self-masking:** Adjacent E–P dots spaced 3–12 kb apart sit inside each other's `±7 kb` Donut and H/V strips, inflating local backgrounds and masking multi-enhancer hubs.
4. **ICE hub absorption:** Equal-row-sum balancing ($\sum_j v_i v_j Y_{ij} = \text{const}$) depresses $v_i$ at biologically active stripe anchors and promoter hubs.
5. **Poisson overdispersion & cancer SV discontinuities:** Structural variants violate reference 1D separation $s_{ij} = |x_j - x_i|$, producing massive off-diagonal step blocks that overwhelm Poisson tails.

**Explicitly Cut from v1 (Deferred to v2):** Diploid/haplotype-resolved EM (`ASHIC`/`HaploHiC` territory) and full SV assembly / CNV ploidy reconstruction (`NeoLoopFinder`/`EagleC` territory; v1 detects and quarantines SV breakpoint blocks into a separate BEDPE track rather than reconstructing neo-assemblies).

---

## 2. Biophysical & Statistical Forward Model (v3.2)

### 2.1 Raw Sparse Count Likelihood & Model-Conditioned Visibility
Model raw upper-triangular banded cis counts $Y_{ij}$ ($1 \le j - i \le W_{\max}$, $W_{\max} \approx 2\text{–}5\text{ Mb}$) directly via Negative-Binomial likelihood:

$$Y_{ij} \sim \mathrm{NB}\big(\mu_{ij},\, \phi_{ij}\big), \qquad \mu_{ij} = v_i v_j M_{ij}, \qquad \mathrm{Var}(Y_{ij}) = \mu_{ij} + \phi_{ij}\mu_{ij}^2$$

where $\phi_{ij} = \phi(s_{ij}, \mu_{ij})$ is a smooth distance- and mean-trended overdispersion curve estimated directly on the working resolution's residuals in outer iterations and held fixed during inner parameter updates.

**NB-Weighted Geometric-Mean-Damped Sinkhorn + Scale Gauge Fix:** Update technical visibility $v_i$ *conditional on* the current mechanistic contact rate $M_{ij}^{(t)}$, **excluding ultra-near-diagonal contacts $|j - i| < d_{\text{ignore}}$** (matching Cooler ICE: `s < 2 kb` in Micro-C and `d < 2` at $\ge 2\text{ kb}$, preventing MNase dangling-end / nucleosome-dimer reads from biasing $v_i$) as well as active focal peak cores $|i - a| \le r_0, |j - b| \le r_0$ and quarantined SV blocks:

$$w_{ij}^{(t)} = \frac{1}{1 + \phi_{ij}^{(t)} \mu_{ij}^{(t)}}, \qquad \tilde{v}_i^{(t+1)} = \sqrt{\, v_i^{(t)} \cdot \frac{\sum_{|j - i| \ge d_{\text{ignore}}} w_{ij}^{(t)} Y_{ij}}{\sum_{|j - i| \ge d_{\text{ignore}}} w_{ij}^{(t)} v_j^{(t)} M_{ij}^{(t)}} \,}$$

followed by log-mean gauge fixing on valid unmasked bins:

$$v_i^{(t+1)} = \frac{\tilde{v}_i^{(t+1)}}{g}, \qquad g = \exp\!\Big(\operatorname{mean}_{i \in \text{valid}} \log \tilde{v}_i^{(t+1)}\Big)$$

rescaling $(P_0, \Delta P_1, \gamma)$ by $g^2$ and setting $v_i = 0$ on unmappable/gap bins. In the ultra-sparse distal zero tail ($\phi_{ij}\mu_{ij} \le 0.01$), $w_{ij}^{(t)} \approx 1$, keeping the linear distal Prony normalizer exact to $\le 0.5\%$ tail error.

---

### 2.2 Mechanistic Ensemble Contact Rate $M_{ij}$

$$M_{ij} = P_{\text{poly}}(s_{ij}, c_i, c_j)\, B_{\text{bg}}(i, j) + \Delta_{\text{stripe}}(i, j) + \Delta_{\text{tether}}(i, j)$$

#### 1. Exact Short-Range Fiber Geometry + Gauge-Fixed State-Dependent Polymer Baseline $P_{\text{poly}}$
- **Exact oligonucleosome diagonals ($1 \le d \le d_{\text{short}}$, $s \le 5\text{ kb}$):** Unconstrained non-negative per-diagonal values $P_0[d]$ inside the Exact NB Zone absorb Micro-C nucleosome packing oscillations and short-range MNase ligation geometry without spline underfitting, joined $C^1$-smoothly to a $\log s$ spline for $s > 5\text{ kb}$.
- **Built-in compartment score $c_i \in [-1, 1]$:** Computed internally via power iteration on the `100 kb` coarsened cis O/E correlation matrix (`< 10 ms` / chromosome, sign-oriented if gene/GC density is supplied; auto-disabled to $c_i \equiv 0$ on chromosomes `< 10 Mb` or single-locus RCMC captures, or optionally imported).
- **Gauge-fixed A/B-state-dependent cohesin shoulder & homotypic affinity:**

$$P_{\text{poly}}(s, c_i, c_j) = \Big[P_0(s) + \tfrac{1}{2}(c_i + c_j)\, \Delta P_1(s)\Big]\, \exp(\kappa_1 c_i c_j), \qquad |\Delta P_1(s)| \le 0.8\, P_0(s)$$

  subject to the **orthogonality gauge constraint**

$$\sum_{s} \omega_{\text{diag}}(s)\, \frac{\Delta P_1(s)}{P_0(s)} = 0$$

  eliminating collinearity between $\Delta P_1(s)$ and $v_i \leftarrow v_i e^{\frac{\alpha}{2} c_i}$ so $\Delta P_1(s)$ captures pure A- vs. B-compartment distance-slope differences (`20–300 kb` cohesin shoulder) with zero gauge drift.

#### 2. Directional 1D Barrier Polarity $(\tau_{k+1/2}^{\leftarrow}, \tau_{k+1/2}^{\rightarrow})$ & Split 1D/3D Insulation
Place sparse, $L_1$-regularized **directional** barrier impedances on half-integer edges $k + \tfrac{1}{2}$ between bins $k$ and $k+1$:
- $\tau_{k+1/2}^{\leftarrow} \ge 0$: arrests **leftward-extruding** cohesin legs stepping $k+1 \to k$ (forward `>` CTCF polarity; left wall of bin $k+1$, i.e., bin $i$'s own leftward-arrest wall sits at $i - \tfrac{1}{2}$).
- $\tau_{k+1/2}^{\rightarrow} \ge 0$: arrests **rightward-extruding** cohesin legs stepping $k \to k+1$ (reverse `<` CTCF polarity; right wall of bin $k$, i.e., bin $j$'s own rightward-arrest wall sits at $j + \tfrac{1}{2}$).

Define total edge impedance $\tau_{k+1/2} = \tau_{k+1/2}^{\leftarrow} + \tau_{k+1/2}^{\rightarrow}$ with 1D prefix sum $T_x = \sum_{k=0}^{x-1} \tau_{k+1/2}$, and directional leg-attenuation prefix sums (with co-oriented read-through ratio $\rho \in [0, 1]$, fitted globally or fixed at $\rho \approx 0.15$):

$$T_x^{(R)} = \sum_{k=0}^{x-1} \big(\tau_{k+1/2}^{\rightarrow} + \rho\, \tau_{k+1/2}^{\leftarrow}\big), \qquad T_x^{(L)} = \sum_{k=0}^{x-1} \big(\tau_{k+1/2}^{\leftarrow} + \rho\, \tau_{k+1/2}^{\rightarrow}\big)$$

Separate pure 1D motor blocking from bounded 3D compartment insulation:

$$B_{\text{ext}}(i, j) = \exp\!\big(-(T_j - T_i)\big), \qquad B_{\text{bg}}(i, j) = (1 - \eta) + \eta\, B_{\text{ext}}(i, j), \qquad \eta \in (0, 1)$$

**Polarity Identifiability & Symmetry Shrinkage:** Because $B_{\text{bg}}(i, j)$ depends only on total impedance $\tau_{k+1/2} = \tau_{k+1/2}^{\leftarrow} + \tau_{k+1/2}^{\rightarrow}$, polarity is identifiable **only** where directional evidence exists (asymmetric stripe launch $\gamma^{\rightarrow}$ vs. $\gamma^{\leftarrow}$, directional stripe termination, or loop-arc asymmetry). Add a weak quadratic symmetry penalty $\lambda_{\text{sym}} \sum_k (\tau_{k+1/2}^{\leftarrow} - \tau_{k+1/2}^{\rightarrow})^2$ so unstriped symmetric boundaries shrink cleanly to $\tau^{\leftarrow} = \tau^{\rightarrow} = \tfrac{1}{2}\tau$ without flat-direction drift.

#### 3. Directional Extrusion Stripes & Barrier/Stripe-Coupled Extrusion Corner Flux
With bin $i$'s own leftward-blocking wall at edge $i - \tfrac{1}{2}$ and bin $j$'s own rightward-blocking wall at edge $j + \tfrac{1}{2}$, the exact interior edges strictly between bins $i$ and $j$ are $i + \tfrac{1}{2}, \dots, j - \tfrac{1}{2}$ for all $j \ge i + 1$ (zero self-attenuation and zero off-by-one bin skipping):

$$\Delta_{\text{stripe}}(i, j) = \Big[\gamma_i^{\rightarrow} e^{-(T_j^{(R)} - T_i^{(R)})} + \gamma_j^{\leftarrow} e^{-(T_j^{(L)} - T_i^{(L)})}\Big]\, s_{ij}^{-\beta_{\text{st}}}\, e^{-s_{ij}/\lambda} \qquad (j \ge i + 1)$$

with sparse $L_1$-penalized $\gamma_i^{\rightarrow}, \gamma_j^{\leftarrow} \ge 0$, shallow $\beta_{\text{st}} \in [0, 0.5]$, and chromosome-wide cohesin processivity $\lambda$.

**1D-Predicted Convergent Extrusion Corner Baseline (Both Double-Barrier and One-Sided Stripe Collisions):**
Let $p_a^{\leftarrow} = 1 - e^{-\tau_{a-1/2}^{\leftarrow}}$ and $p_b^{\rightarrow} = 1 - e^{-\tau_{b+1/2}^{\rightarrow}}$ denote the directional barrier arrest probabilities at anchors $a$ and $b > a$. Under 1D renewal extrusion kinetics, corner arrest arises from **both** symmetric two-sided barrier stalling ($p_a^{\leftarrow} p_b^{\rightarrow}$, even when stripes are weak) **and** asymmetric/one-sided stripes colliding with an opposing barrier ($\gamma_a^{\rightarrow} p_b^{\rightarrow} + p_a^{\leftarrow} \gamma_b^{\leftarrow}$):

$$f_{ab}^{\text{ext}} = \Big[\kappa_{\text{bb}}\, p_a^{\leftarrow} p_b^{\rightarrow} + \kappa_{\text{sb}}\big(\gamma_a^{\rightarrow} p_b^{\rightarrow} + p_a^{\leftarrow} \gamma_b^{\leftarrow}\big)\Big]\, \exp\!\Big(-\tfrac{1}{2}\big(T_b^{(R)} - T_a^{(R)} + T_b^{(L)} - T_a^{(L)}\big)\Big)\, s_{ab}^{-\beta_{\text{ap}}}\, e^{-s_{ab}/\lambda}$$

with only 3 global scalars $(\kappa_{\text{bb}}, \kappa_{\text{sb}}, \beta_{\text{ap}})$ fitted per chromosome (zero per-pair degrees of freedom).

#### 4. Sparse Focal Tethers & Mechanistic Attribution (Excluded-Volume-Adapted Polymer PSF)

$$\Delta_{\text{tether}}(i, j) = P_0(s_{\text{ref}}) \sum_{(a, b) \in \mathcal{A}} f_{ab}\, \tilde{\psi}_{ab}(i, j)\, \exp\!\big(-|T_i - T_a| - |T_j - T_b|\big), \qquad f_{ab} \ge 0$$

- **Summit-Normalized Polymer Brownian-Bridge PSF:**

$$\sigma_{\text{free}}^2(s) = s + l_p, \qquad \sigma_{\text{loop}}^2(i, j \mid a, b) = (j - i) + l_p - \frac{\big|[i, j] \cap [a, b]\big|^2}{s_{ab} + \ell_0}$$

$$\psi_{ab}(i, j) = \Big[\big(\sigma_{\text{loop}}^2(i, j \mid a, b)\big)^{-\alpha_{\text{PSF}}} - \big(\sigma_{\text{free}}^2(s_{ij})\big)^{-\alpha_{\text{PSF}}}\Big]_+ \cdot \chi_{\text{taper}}(i - a, j - b), \qquad \tilde{\psi}_{ab}(i, j) = \frac{\psi_{ab}(i, j)}{\psi_{ab}(a, b)}$$

  where:
  - $l_p \approx 1.5\text{ kb}$ (persistence scale) and $\ell_0 \approx 0.5\text{–}1.5\text{ kb}$ (effective capture length, all in genomic kb),
  - $\alpha_{\text{PSF}} \in [1.0, 1.5]$ is fitted globally per chromosome/dataset to match real excluded-volume / fractal interphase scaling ($\alpha \approx 1.1\text{–}1.25$) rather than hardcoding Gaussian $\alpha = 3/2$,
  - $\tilde{\psi}_{ab}(a, b) \equiv 1$ and $s_{\text{ref}} = 5\text{ kb}$ (past the protocol-sensitive `< 3 kb` oligonucleosome zone) make $f_{ab} \ge 0$ a depth-invariant **relative contact occupancy index** (`rel_occupancy`, with no arbitrary hard cap at `1.0`),
  - $\chi_{\text{taper}}$ is a $C^1$ cosine taper vanishing at $|i - a| + |j - b| = r_{\max}(s_{ab})$, and $\exp(-|T_i - T_a| - |T_j - T_b|)$ equals $1$ at $(a, b)$ while shearing exterior halos at flanking CTCF boundaries.
- **Mechanistic Decomposition:** Every called focal peak $(a, b)$ retains full recall via $f_{ab} \ge 0$ while decomposing into cohesin-extrusion corner attribution $\pi_{ab}^{\text{ext}} = \min\!\big(1,\, f_{ab}^{\text{ext}} / f_{ab}\big)$ and affinity excess $f_{ab}^{\text{aff}} = \max\!\big(0,\, f_{ab} - f_{ab}^{\text{ext}}\big)$. (Long-range E–P pairs $> 100\text{ kb}$ can still depend partially on cohesin for encounter frequency, so degron evaluation strictly tests $\pi_{ab}^{\text{ext}}$ within distance-matched strata.)
- **Scope Honesty on 3-Way Contacts:** Joint PSF deconvolution resolves 2D halo overlap and clustered E–P self-masking, not non-overlapping transitive 3-way A–C hubs ($|C - B| > r_{\max}$), which are unidentifiable from marginal 2D matrices without multi-way reads (Tri-C / Pore-C / ORCA).

---

## 3. Sparse Inference, Exact Adjoint Gradients, Guardrails, and Rust Systems Design

### 3.1 Adaptive Exact-Zone + Ring-Buffered $O((P+1) \cdot R \cdot N)$ Prony Normalizer & Exact `Dd` Adjoint
Partition the cis band $1 \le j - i \le W_{\max}$ per chromosome into:

1. **Exact NB Zone:**
   - All nonzero pixels ($Y_{ij} > 0$),
   - Near-diagonal pixels $s_{ij} \le W_{\text{near}}$, chosen adaptively so $\max_{s > W_{\text{near}}} \bar{\phi}(s)\bar{\mu}_{\text{bg}}(s) \le 0.01$ with a safety cap $W_{\text{near}} \le W_{\text{near,max}}$ (`<= 250` bins on whole chromosomes; unconstrained on single-locus RCMC),
   - Sparse active stripe shafts ($\gamma_i^{\rightarrow} > 0$ or $\gamma_j^{\leftarrow} > 0$, typically 1–5% of bins, cost $O(|\mathcal{S}| W_{\max})$),
   - Active tether supports $\bigcup_{(a,b) \in \mathcal{A}} \text{supp}(\tilde{\psi}_{ab})$ and quarantined SV blocks.
2. **Ultra-Sparse Distal Zero Tail ($W_{\text{near}} < j - i \le W_{\max}$, $Y_{ij} = 0$, outside stripes/tethers):**
   Use $\ell_0 \approx -\mu_{ij}^{\text{bg}}$. Expand $P_0(s) \approx \sum_{r=1}^R w_r e^{-\omega_r s}$ and $\Delta P_1(s) \approx \sum_{r=1}^R \tilde{w}_r e^{-\omega_r s}$ sharing $R \approx 10\text{–}12$ rates constrained to $\omega_r \ge 0.2 / W_{\max}$ (preventing cancellation in $A^{\text{left/right}}$), and $\exp(\kappa_1 c_i c_j) \approx \sum_{p=0}^{P-1} \frac{\kappa_1^p}{p!} c_i^p c_j^p$ ($P = 4$). Using $P + 1 = 5$ ring-buffered left-to-right and right-to-left recurrences (window length $W_{\max}$, **`~1 MB` scratch RAM**):

$$F_{r,p}[j] = e^{-\omega_r - \tau_{j-1/2}}\Big(F_{r,p}[j - 1] + v_{j - 1} c_{j - 1}^p\Big)$$

$$A_{r,p}^{\text{left}}[j] = e^{-\omega_r W_{\text{near}} - (T_j - T_{j - W_{\text{near}}})} F_{r,p}[j - W_{\text{near}}] - e^{-\omega_r W_{\max} - (T_j - T_{j - W_{\max}})} F_{r,p}[j - W_{\max}]$$

   (and symmetric right-to-left flux $A_{r,p}^{\text{right}}[i]$ over $j \in [i + W_{\text{near}} + 1,\, i + W_{\max}]$), plus the barrier-free $(1 - \eta)$ compartment floor and exact inclusion-exclusion subtraction on Exact-Zone pixels.
3. **Exact Windowed Barrier Gradient $\partial \mathcal{L}_{\text{distal}} / \partial \tau_{k+1/2}$ in Two Ring-Buffered Passes + Double-Double (`Dd`):**
   Combining the symmetric $P_0$ terms with both asymmetric $\tfrac{1}{2}(c_i + c_j)\Delta P_1$ cross-terms ($c_i^{p+1} c_j^p + c_i^p c_j^{p+1}$), accumulate the scalar sums `leave[k]` (during the left-to-right pass) and `enter[k]` (during the right-to-left pass) into two `Vec<f64>` buffers (`~4 MB` total on `chr1`):

$$\text{enter}[k] = \eta \sum_{r=1}^R \sum_{p=0}^{P-1} \frac{\kappa_1^p}{p!}\left[w_r\, v_k c_k^p A_{r,p}^{\text{right}}[k] + \tfrac{1}{2}\tilde{w}_r\Big(v_k c_k^{p+1} A_{r,p}^{\text{right}}[k] + v_k c_k^p A_{r,p+1}^{\text{right}}[k]\Big)\right]$$

$$\text{leave}[k] = \eta \sum_{r=1}^R \sum_{p=0}^{P-1} \frac{\kappa_1^p}{p!}\left[w_r\, v_k c_k^p A_{r,p}^{\text{left}}[k] + \tfrac{1}{2}\tilde{w}_r\Big(v_k c_k^{p+1} A_{r,p}^{\text{left}}[k] + v_k c_k^p A_{r,p+1}^{\text{left}}[k]\Big)\right]$$

   Then one linear pass in **compensated double-double (`Dd`, ~106-bit)** arithmetic (reusing `rusty-hiccups-core`'s existing `Dd` type; worst-case drift $\sim 10^{-23}$ over $N = 250{,}000$, with free $O(1)$ boundary check $|G[N - 1]| < 10^{-12}$ and no $O(W_{\max}^2)$ checkpoints) yields the exact distal straddling gradient for every edge $k + \tfrac{1}{2}$:

$$G[k] = G[k - 1] + \text{enter}[k] - \text{leave}[k]$$

### 3.2 Post-TAD SV Quarantine, Calibrated OMP Deconvolution, and Halo-Spike Filter
1. **Post-1D-Barrier SV / Rearrangement Quadrant Quarantine:** Run strictly on **residuals after fitting the 1D barrier/TAD model $B_{\text{bg}}$** (so normal lower-left TAD interiors are already absorbed). Flag off-diagonal blocks $[a \pm W_{\text{sv}}, b \pm W_{\text{sv}}]$ ($W_{\text{sv}} \approx 25\text{–}50\text{ kb}$) exhibiting **non-TAD step geometries**—specifically bright **upper-right** ($i < a, j > b$, further from the diagonal), **upper-left**, or **lower-right** quadrants detached from the diagonal, or sustained $> 10\times$ multi-bin block jumps over $\ge 25 \times 25\text{ kb}$ violating monotonic $P_0(s)$ decay. Emit flagged breakpoints to `*.sv_candidates.bedpe` and mask them from polymer tether fitting.
2. **Matched-Filter Score Scan & Independent Overlap-Cluster OMP:**
   - Compute the Rouse-bridge score statistic $Z_{\text{PSF}}(a, b)$ across candidate pixels, pooling counts over $\text{supp}(\tilde{\psi}_{ab})$ to recover sub-kb loops without pixel starvation.
   - Enforce minimum physical summit separation $d_{\min} = \max(\Delta x, \lfloor l_p / 2 \rfloor)$ and partition candidates into **connected PSF-overlap components** (typically 1–50 candidates per microcompartment/TAD, solved independently in parallel across Rayon threads).
   - Within each component, run forward **Orthogonal Matching Pursuit (OMP)** with active-set NB updates ($f_{\mathcal{A}_c} \ge 0$), $\pm 1$-bin discrete coordinate snapping, and backward pruning.
3. **Calibrated Leave-One-Tether-Out Conditional LRT & Resolution-Invariant BH-FDR:**
   - For every active tether $(a, b) \in \mathcal{A}_c$, compute its leave-one-out profile likelihood-ratio statistic $\Lambda_{ab} = 2\big(\ell_{\text{NB}}(\hat{f}_{ab}, \hat{f}_{-ab}) - \ell_{\text{NB}}(0, \tilde{f}_{-ab})\big)$.
   - **Small-count & post-selection calibration:**
     - When total support null expectation $\sum_{\text{supp}} \mu^{(0)} \ge 15$: one-sided $\tfrac{1}{2}\chi_1^2$ tail with local Šidák multiplicity adjustment for $\pm 1$-bin coordinate snapping.
     - When $\sum_{\text{supp}} \mu^{(0)} < 15$ (sparse 200 bp – 1 kb regime): deterministic **Lugannani–Rice saddlepoint tail** on the matched-filter NB linear sum $S_{ab} = \sum_{(i,j)\in\text{supp}} c_{ij} Y_{ij}$ with cumulant generating function $K(t) = -\sum \phi_{ij}^{-1}\log\!\big(1 - \phi_{ij}\mu_{ij}^{(0)}(e^{t c_{ij}} - 1)\big)$, whose unique root $\hat{t} \in \big(0,\, \min c_{ij}^{-1}\log(1 + (\phi_{ij}\mu_{ij}^{(0)})^{-1})\big)$ yields `< 1%` tail accuracy down to $p = 10^{-300}$ in ~100 ns without Monte Carlo noise.
   - **Resolution-invariant BH denominator $M_{\text{eff}}$:** Compute BH-FDR $q$-values against the total number of **non-empty $d_{\min} \times d_{\min}$ physical PSF resolution cells** ($d_{\min} = \max(\Delta x, \lfloor l_p/2 \rfloor) \approx 750\text{ bp}$) in the evaluated band—preventing both post-selection under-counting (`|\mathcal{A}|`) and sub-kb pixel-grid over-penalization at `200–500 bp`.
4. **Polymer Halo-Consistency Spike Filter (Exact Deviance Split):**
   - Decompose $\Lambda_{ab} = \Delta\ell_{\text{center}} + \Delta\ell_{\text{halo}}$ into the central pixel $(a, b)$ and flanking support $\text{supp}(a, b) \setminus \{(a, b)\}$. Reject as `technical_spike` iff $\Delta\ell_{\text{halo}} < 0.1\,\Lambda_{ab}$ (capturing $\Delta\ell_{\text{halo}} \le 0$ spikes cleanly) **and** the barrier-/visibility-weighted predicted halo excess $\hat{\mu}_{\text{halo}}^{\text{tether}} \ge 3.0$ **and** $p_{\text{halo}} < 0.01$—preserving genuine low-count distal loops.

### 3.3 Multigrid Chromosome-Streaming Pipeline & Memory Budget
Building directly on `rusty-hiccups-core` (`CoolerReader` + compact **`f32`** raw-count `ChromMatrix` banded CSR: exact for every integer up to `16,777,216`, supports fractional `.cool` files seamlessly, and saves `~150 MB` on 1 kb `chr2` over `f64` counts):
1. **Stream one chromosome at a time** (~`290 MB` CSR on 1 kb `chr2`, `~1 MB` ring-buffered Prony scratch + `~4 MB` `enter`/`leave` buffers), maintaining comfortable **`< 4 GB`** whole-genome peak RSS headroom (with optional chunk-index eviction between chromosomes if RSS budget is tight).
2. **Coarse `5 kb` 3-Stage 1D Field Initialization (`< 0.5 s` / chrom):** Coarsen the in-memory `1 kb` / `500 bp` CSR to `5 kb` on the fly; compute `100 kb` cis compartment score $c_i$ (`< 10 ms`); initialize strictly in 3 stages so A/B compartment switches never leak into fake CTCF barriers:
   - *Stage 2a:* Converge $(v, P_0, c_i, \kappa_1, \Delta P_1)$ with $\tau = \gamma = 0$;
   - *Stage 2b:* Unlock sparse $L_1$ barriers $(\tau, \eta)$ on compartment-residual insulation;
   - *Stage 2c:* Unlock directional stripes $(\gamma^{\rightarrow}, \gamma^{\leftarrow}, \lambda)$ and alternate with focal-peak-masked $v_i$.
3. **Fine `1 kb` / `500 bp` Refinement (`~1–2 s` / chrom):** Prolongate smooth fields, **re-estimate $\phi(s, \mu)$ directly on fine-grid residuals** (never prolongate $\phi^{(5\text{kb})}$), fit exact `< 5 kb` diagonals $P_0[1..d_{\text{short}}]$ and global $(\alpha_{\text{PSF}}, \ell_0)$, run a **1-pass fine-grid 1D barrier/stripe birth score scan** (using exact $O(N)$ `Dd` $\partial\mathcal{L}/\partial\tau_{k+1/2}\big|_{\tau=0}$ and short-range `3–150 kb` stripe scores so fine-scale promoter/sub-TAD stripes invisible at `5 kb` are recovered), refine sparse barriers/stripes, and run 2–3 fine-grid damped NB-Sinkhorn sweeps (excluding $|j - i| < d_{\text{ignore}}$).
4. **Parallel Local 2D Tether OMP (`~0.5–1.5 s` / chrom):** Post-1D SV quadrant quarantine → slab-parallel $Z_{\text{PSF}}$ scan → parallel component OMP + calibrated conditional LRT / Lugannani–Rice saddlepoint + deviance-split halo-spike filter.
- **Target Performance (Whole-Genome Human 1 kb Micro-C, 8–16 CPU cores):** **`~1.5–3.5 min`** wall time, **`< 4 GB` peak RSS**, 100% bit-for-bit deterministic across `-t`.

---

## 4. Non-Circular 4-Pillar Validation Suite

Benchmark `rusty-loops` against **`rusty-hiccups` (`cooltools dots` parity)**, **`Mustache`**, **`Chromosight`**, **`HiC-DC+`**, **`StripePy`** (stripes), **`Peakachu` / `Polaris`** (supervised ML references), and **`HIPPS-DIMES` / `PHi-C2`** (on RCMC single-locus subsets):

1. **Ultra-Deep RCMC Depth & Resolution Truth (`GSE207225`, 5 loci: *Klf1*, *Ppm1g*, *Fbn2*, *Sox2*, *Nanog*):**
   - Evaluate genome-wide mESC Micro-C (`GSE178982`, 100% / 50% / 25% depth) against curated Goel et al. microcompartments and independent H3K27ac / ATAC / Med1 / Pol II enrichment of newly unmasked E–P calls.
   - **Resolution-stability test (`2 kb → 1 kb → 500 bp → 250 bp`):** Verify polymer PSF pooling eliminates the sub-kb single-pixel starvation dropoff while rejecting 1-bin technical spikes.
2. **Blind CTCF Motif Polarity & Acute Genetic Degrons (`GSE207225` + `GSE178982` WT / RAD21 / CTCF / WAPL / Pol II):**
   - **Blind polarity test:** Evaluate inferred $(\tau^{\leftarrow}, \tau^{\rightarrow})$ at barriers with nonzero directional evidence against sequence-level forward `>` vs. reverse `<` CTCF ChIP-exo/motif orientation (never used during fitting).
   - **Distance-matched degron stratification:** Within narrow distance strata (`25–75 kb`, `75–200 kb`, `200–500 kb`), test WT-only $\pi_{ab}^{\text{ext}}$ vs. $f_{ab}^{\text{aff}}$ prediction of acute RAD21-IAA / CTCF-IAA loop loss (including one-sided stripe-to-barrier and unstriped CTCF–CTCF corners) and upward $\Delta\lambda$ upon WAPL depletion.
3. **Functional CRISPRi + 3D Microscopy / Multi-Way Validation:**
   - K562 deep Micro-C (`GSE206131`) plugged into **Activity-by-Contact (ABC)** on distal E–P pairs ($> 50\text{ kb}$) in `ENCODE-rE2G`; **2–5 kb mESC ORCA** (*Sox2*, *Nanog*, *Fbn2*); targeted viewpoint Tri-C; plus SV breakpoint quarantine audit on rearranged K562 / ENCODE A673 chromosomes (verifying zero false quarantine of normal TAD corners).
4. **3D Langevin Polymer MD (`polychrom` / OpenMM) Misspecification Stress Test:**
   - Non-Gaussian excluded-volume polymers ($\alpha \approx 1.1\text{–}1.2$) with directional CTCF barriers, asynchronous extruding LEFs, saturating sticky E–P beads, and injected 1-bin Poisson/NB technical spikes — verifying true sticky-pair F1, mechanistic separation from LEF corners, spike rejection, and calibrated empirical null FPR under full-$M_{\text{eff}}$ + saddlepoint testing.

---

## 5. Phase 0 Execution Plan & Quantitative Go/No-Go Gates

**Phase 0 Datasets:** All **5 mESC RCMC loci (`GSE207225`, WT + RAD21-IAA at 500 bp & 1 kb)** + **chr18/chr19 of 1 kb genome-wide mESC Micro-C (`GSE178982`, WT + RAD21)** + **rearranged chr9/chr16 of ENCODE A673 (`1 kb` & `500 bp`)** + one **2 Mb non-Gaussian `polychrom` simulation**. Tune hyperparameters strictly on `polychrom` + *Klf1*/*Fbn2*; hold out *Ppm1g*/*Sox2*/*Nanog* for evaluation.

| Gate | Testbed | Hard Pass Criterion |
|---|---|---|
| **Gate 0 (Step 0 Foundation)** | **COMPLETE (`rusty-hiccups` v0.0.1)** on HFF & whole-genome ENCODE A673 (`10 kb – 500 bp`) | **PASSED:** $r = 1.000000000000$ expected parity & `0.921` Jaccard vs. `cooltools dots`; whole-genome 1 kb in `28.44 s / 3.59 GB` (`chr1` in `3.03 s`); 100% thread-deterministic |
| **Gate 1 (1D Field Stability, Gauge & Polarity)** | 5 RCMC loci + `chr19` Micro-C (restarts, bio-replicates, blind CTCF motifs) | Restart $r \ge 0.95$ & bio-replicate $r \ge 0.85$ on $(v, \Delta P_1, \tau, \gamma, f)$; blind CTCF `>`/`<` polarity AUROC $\ge 0.80$ at barriers with directional evidence; conditional $v_i$ absorbs significantly less E–P hub mass than frozen ICE |
| **Gate 2 (Multigrid + `Dd` Prony Adjoint & Speed)** | `proptest` exact gradient check + `chr18`/`chr19` 1 kb `GSE178982` ($W_{\max} = 3\text{ Mb}$) + RCMC adaptive $W_{\text{near}}$ | Analytical `Dd` Prony $\partial/\partial\tau$ & $\partial/\partial v$ match brute-force finite differences to `< 1e-10`; total NB log-likelihood rel. error `< 1e-3`; projected whole-genome 1 kb runtime $\le 3.5\text{ min}$ and peak RSS `< 4 GB` |
| **Gate 3a (Microcompartment & Sub-kb Stability)** | Held-out *Ppm1g*, *Sox2*, *Nanog* RCMC + downsampled / `500 bp` Micro-C | Beats Step 0 (`cooltools dots`) and `Mustache` on clustered $< 50\text{ kb}$ E–P precision–recall, and retains $\ge 75\%$ anchor concordance across `1 kb → 500 bp` without 1-bin spike inflation |
| **Gate 3b (`polychrom` Null Calibration + SV Quarantine)** | 2 Mb non-Gaussian `polychrom` MD (with injected 1-bin spikes) + A673 `chr9`/`chr16` | $\ge 0.80$ F1 on true sticky beads vs. LEF corners; $> 90\%$ rejection of injected 1-bin spikes; empirical null FPR $\le 0.05$ at nominal FDR $0.05$; zero SV-edge snowball clusters and `< 1%` false quarantine of normal TAD corners on A673 |
| **Gate 4 (Distance-Matched Degron Attribution)** | All 5 RCMC loci + `chr18`/`chr19` `GSE178982` ($n \ge 100$/stratum) | Distance-matched RAD21-sensitivity AUROC $\ge +0.10$ for $\pi_{ab}^{\text{ext}}$ (capturing both double-barrier and one-sided stripe-to-barrier corners) over distance + corner-score baseline, plus significant partial Spearman $\rho$ vs. $\log_2(\text{FC}_{\text{RAD21/WT}})$ |
