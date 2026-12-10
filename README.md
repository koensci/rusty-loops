# rusty-loops

Pure-Rust, CPU-only, bit-deterministic biophysical deconvolution engine for ultra-high-resolution chromatin **loops, directional extrusion stripes, barrier impedances, and enhancer–promoter microcompartments** (200 bp – 10 kb Micro-C, RCMC, and deep Hi-C).

See [PROPOSAL.md](PROPOSAL.md) for the mathematical specification (v3.2 Design Freeze) and Phase 0 validation gates.

## Quick Start

```bash
cargo build --release

# Deconvolve 1 kb Micro-C / RCMC into loops, barriers, directional stripes, and quarantined SV blocks
./target/release/rusty-loops sample.mcool::resolutions/1000 \
  -o loops.bedpe \
  --barriers-out barriers.bed \
  --stripes-out stripes.bed \
  --sv-out sv_blocks.bedpe \
  --max-dist 2000000 -t 8 -v

# Run unit tests & property tests (Prony adjoint vs. brute-force + finite differences)
cargo test --workspace

# Run the pure-Rust 3D off-lattice Langevin bead-spring polymer misspecification benchmark
cargo run --release --example polymer3d_bench
```

## Architecture (`#![forbid(unsafe_code)]`, MIT)
- `crates/rusty-loops-core`:
  - `dd`: 106-bit compensated double-double arithmetic (`Dd`) for zero-cancellation Prony adjoints.
  - `matrix`: Compact `f32` upper-triangular banded CSR (`BandMatrix`), on-the-fly integer-factor coarsening (`1 kb → 5 kb`), whole-chromosome `200 kb` cis O/E compartment eigenvector, and `20 kb` local capture eigenvector for RCMC / Capture-C.
  - `io`: Pure-Rust streaming HDF5 `.mcool`/`.cool` reader (`hdf5-pure`) and `.pairs`/`.pairs.gz` reader with single-pass coarse cis accumulation.
  - `prony`: Householder-QR Prony distal normalizer ($< 10^{-5}$ rel. error) and exact two-pass `Dd` windowed barrier adjoint $\partial\mathcal{L}_{\text{distal}}/\partial\tau_{k+1/2}$ ($< 10^{-11}$ vs. brute force).
  - `model1d`: `5 kb → fine` multigrid 1D field solver with `B_bg`-conditioned $P_0(s)$, TAD-immune adjacent-diagonal NB overdispersion $\phi(s)$, L1 proximal barriers $(\tau^{\leftarrow}, \tau^{\rightarrow})$, symmetric continuous-shaft directional extrusion stripes $(\gamma^{\rightarrow}, \gamma^{\leftarrow}, \lambda)$, and fixed-slab deterministic Rayon reductions.
  - `psf` & `deconvolve`: Excluded-volume Rouse Brownian-bridge PSF, Butler lattice-corrected Lugannani–Rice NB-sum saddlepoint, resolution-invariant $M_{\text{eff}}$ BH-FDR, post-1D-barrier `50 kb` SV quarantine, lazy dirty-tracked parallel connected-component OMP with `±1`-bin snapping, per-tether 8-octant (lower-5-of-8) local pedestal `alpha_loc`, deviance-split 1-bin spike filter, and dimensionless convergent barrier/stripe extrusion attribution (`extrusion_fraction` vs. `affinity_occupancy`).
- `crates/rusty-loops-cli`: Thin `clap` CLI streaming one chromosome at a time.

## Verified Benchmarks (Apple Silicon, `-t 8`)

### 1. Whole-Genome 1 kb Human Cancer Micro-C (ENCODE A673, 24 chroms, `1.68B` contacts, `--max-dist 2000000`)
- **Wall time:** `172.3 s` (`2m 52s`); `chr1` (`35.5M` px) in `11.3 s`
- **Memory:** `2.19 GB` peak footprint (`3.67 GB` max RSS)
- **Output:** `88,916` loops (`11,300` `< 50 kb`), `55,898` barriers, `1,347` directional stripes, `1,009` 1-bin spikes rejected, `366` cancer rearrangement SV blocks quarantined (top 8 blocks at `80–105×` fold hit known recurrent human LCR inversions/duplications including 15q13.2, 2q13, 5q35, 16p13.11, 17p11.2, 7q11.23)

### 2. Diploid HFF Micro-C `chr2` (`242 Mb`) & Blind ENCODE CTCF Concordance (`ENCSR163ULN` + JASPAR `MA0139.1`)
- **Performance & determinism:** 10 kb in `0.99 s` (`0` SVs, bit-identical `-t 1` vs `-t 8`); 1 kb (`40.3M` px) in `14.3 s`, `1.69 GB` peak footprint (`0` SVs)
- **Blind 1D stripe polarity (zero sequence/ChIP input):**
  - 1 kb: `89.3%` CTCF ChIP overlap (`5.11×` control), **`92.5%` motif-strand concordance** (`160/173`, `65/65 = 100%` rightward `+`, Fisher $p = 6.5 \times 10^{-35}$)
  - 10 kb: **`85.4%` motif-strand concordance** (`628/735`, OR = `48.1`, Fisher $p = 1.8 \times 10^{-90}$)
- **Blind convergent CTCF loop orientation (`+ / -`):**
  - 10 kb `extrusion_fraction >= 0.3`: `95.0%` both-CTCF, **`87.8%` convergent**, `0.0%` divergent
  - 1 kb `extrusion_fraction >= 0.3`: `66.1%` both-CTCF, **`74.2%` convergent**, `0.0%` divergent; top-1000 LRT loops `89.7%` both-CTCF, **`83.8%` convergent** (`1.1%` divergent)

### 3. Curated RCMC Microcompartments (Goel et al. 2023 `GSE207225`, `1,091` curated loops, ±3 kb)
- **Biological replicate stability (`WT_BR1` vs `WT_BR2`, 1 kb):** `rel_occupancy` Pearson **`r = 0.9092`**
- **1 kb:** **F1 = `0.522`** (`P = 65.9%`, `R = 43.3%`) vs. `rusty-hiccups` `0.429` (`R = 27.8%`); `< 50 kb` **F1 = `0.500`** (`R = 45.1%`) vs. `0.280` (`R = 16.7%`)
- **500 bp:** **F1 = `0.588`** (`P = 66.9%`, `R = 52.4%`) vs. `rusty-hiccups` `0.475` (`R = 31.4%`)

### 4. 3D Off-Lattice Langevin Bead-Spring Polymer (`examples/polymer3d_bench.rs`)
- **1D directional stripes:** `6/6` ground-truth oriented CTCF anchors localized to `0–1 kb` in WT; `0` in cohesin-depleted IAA
- **2D loops:** `3/3` CTCF extrusion corners recovered in WT (`0/3` in IAA, mean `pi_ext = 0.30`); `5/5` sticky E–P microcompartments (including `5 kb`-spaced pair) recovered in WT (`5/5` persist in IAA, `pi_ext = 0.00` on all 5)
