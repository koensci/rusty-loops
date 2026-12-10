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

# Run the pure-Rust decorrelated 3D off-lattice Langevin bead-spring polymer benchmark
cargo run --release --example polymer3d_bench
```

## Architecture (`#![forbid(unsafe_code)]`, MIT)
- `crates/rusty-loops-core`:
  - `dd`: 106-bit compensated double-double arithmetic (`Dd`) for zero-cancellation Prony adjoints.
  - `matrix`: Compact `f32` upper-triangular banded CSR (`BandMatrix`), complete-diagonal integer-factor coarsening (`1 kb → 5 kb`), and whole-chromosome `200 kb` cis O/E compartment eigenvector (auto-disabled on `< 10 Mb` single-locus captures).
  - `io`: Pure-Rust streaming HDF5 `.mcool`/`.cool` reader (`hdf5-pure`) and `.pairs`/`.pairs.gz` reader with single-pass `200 kb` coarse cis accumulation.
  - `prony`: Householder-QR Prony distal normalizer (`P = 6` Taylor channels, `< 5e-5` rel. error) and exact two-pass `Dd` windowed barrier adjoint $\partial\mathcal{L}_{\text{distal}}/\partial\tau_{k+1/2}$ (`< 1e-11` vs. brute force).
  - `model1d`: `5 kb → fine` multigrid 1D field solver using sliced $O(N + W_{\max})$ deterministic slabs, `B_bg`-conditioned $P_0(s)$, TAD-immune adjacent-diagonal NB overdispersion $\phi(s)$, L1 proximal barriers $(\tau^{\leftarrow}, \tau^{\rightarrow})$ with `±5 kb` stripe-launch & flank-asymmetry polarity, symmetric continuous-shaft directional extrusion stripes $(\gamma^{\rightarrow}, \gamma^{\leftarrow})$ with profiled processivity $\lambda$, and damped NB-Sinkhorn visibility.
  - `psf` & `deconvolve`: Excluded-volume Rouse Brownian-bridge PSF, Butler lattice-corrected Lugannani–Rice NB-sum saddlepoint (with NB score weights & positive-tail guard), TAD-immune Genomic-Control PSF spatial-correlation calibration (`tau_spatial`), unconditional geometric resolution-invariant $M_{\text{eff}}$ with genome-wide BH-FDR, post-1D-barrier `50 kb` SV quarantine, lazy dirty-tracked parallel connected-component OMP with `±1`-bin snapping, pre-LRT 1-bin spike excision, per-tether 8-octant local pedestal `alpha_loc`, true profile leave-one-out LRT, and exact 2×2 active-set NNLS extrusion attribution.
- `crates/rusty-loops-cli`: Thin `clap` CLI streaming one chromosome at a time with validated flags and flushed BED/BEDPE writers.

## Post-Audit Benchmarks (Apple Silicon, `-t 8`, Single Consistent Build)

### 1. Whole-Genome 1 kb Human Cancer Micro-C (ENCODE A673, 24 chroms, `1.68B` contacts, `--max-dist 2000000`)
- **Wall time:** `159.6 s` (`2m 40s`); `chr1` (`35.5M` px) in `12.5 s`
- **Memory:** `1.43 GB` peak footprint (`2.01 GB` max RSS)
- **Output (genome-wide BH-FDR `q <= 0.05`):** `50,901` loops (`5,619` `< 50 kb`; `880` with `extrusion_fraction >= 0.2`), `55,137` barriers, `1,151` directional stripes, `1,551` 1-bin spikes rejected, `339` quarantined structural blocks (highest-fold `80–105×` loci include known recurrent human LCR inversions/duplications such as 15q13.2, 2q13, 5q35, 16p13.11, 17p11.2, 7q11.23)

### 2. Diploid HFF Micro-C `chr2` (`242 Mb`) & Blind ENCODE CTCF Validation (`ENCSR163ULN` + JASPAR `MA0139.1`, Zero Sequence/ChIP Input)
- **Performance & determinism:** 10 kb in `0.76 s` (`0` SVs, bit-identical `-t 1` vs `-t 8`); 1 kb (`40.3M` px) in `12.98 s`, `894 MB` peak footprint (`1.16 GB` max RSS, `1` SV block)
- **Blind 1D directional stripes:**
  - 1 kb (`n = 82`): `96.3%` CTCF ChIP overlap (`4.94×` ctrl), **`93.5%` motif-strand concordance** (`58/62`, `30/30 = 100%` rightward `+`, `28/32 = 87.5%` leftward `-`, Fisher $p = 1.0 \times 10^{-13}$)
  - 10 kb (`n = 911`): `75.1%` CTCF ChIP overlap (`1.67×` ctrl), **`91.2%` motif-strand concordance** (`469/514`, OR = `111.3`, Fisher $p = 4.9 \times 10^{-90}$)
- **Blind polarized 1D barriers:**
  - 1 kb (`n = 3,684`, `38.4%` CTCF vs `16.9%` ctrl = `2.27×`): polarized subset **`73.7%` motif-strand concordance** (`199/270`, OR = `7.89`, $p = 1.6 \times 10^{-15}$)
  - 10 kb (`n = 1,069`, `65.6%` CTCF vs `39.8%` ctrl = `1.65×`): polarized subset **`67.9%` motif-strand concordance** (`148/218`, OR = `4.65`, $p = 6.8 \times 10^{-8}$)
- **Loop CTCF enrichment & convergent (`+ / -`) orientation:**
  - 10 kb ALL (`n = 800`): `84.9%` both-CTCF, `79.6%` convergent (`0.8%` div); `ext >= 0.3` (`n = 110`): `99.1%` both-CTCF, **`91.1%` convergent**, `0.0%` divergent
  - 1 kb ALL (`n = 7,333`): `56.1%` both-CTCF, `63.8%` convergent (`2.9%` div); top-1000 LRT: `90.9%` both-CTCF, **`84.6%` convergent** (`0.5%` div)

### 3. Curated RCMC Microcompartments (Goel et al. 2023 `GSE207225`, `1,091` curated loops on `chr5`+`chr8`, ±3 kb)
- **Bio-replicate stability (`WT_BR1` vs `WT_BR2`, 1 kb):** `493` vs `520` calls, `63.7%` anchor overlap (`314/493`), matched `rel_occupancy` Pearson **`r = 0.9684`**; `1 kb → 500 bp` retention **`73.0%`** (`360/493`)
- **1 kb:** ALL (`261` calls): `P = 78.5%`, `R = 25.9%`, `F1 = 0.390` (`< 50 kb`, `61` calls: `P = 70.5%`, `R = 32.7%`, `F1 = 0.447` vs `rusty-hiccups` `26` calls `P = 88.5%`, `R = 16.7%`, `F1 = 0.280`). Matched-K `top 257`: `P = 78.6%`, `R = 25.7%`, `F1 = 0.387` vs `rusty-hiccups` `P = 94.6%`, `R = 27.8%`, `F1 = 0.429`
- **500 bp:** ALL (`446` calls): `P = 69.3%`, `R = 35.8%`, `F1 = 0.472` (`< 50 kb`: `P = 49.0%`, `R = 48.8%`, `F1 = 0.489`). Matched-K `top 306`: `P = 77.5%`, `R = 28.5%`, `F1 = 0.417` vs `rusty-hiccups` `P = 97.4%`, `R = 31.4%`, `F1 = 0.475`
- **Acute RAD21-IAA (`DMSO_BR1` vs `IAA_BR1`, 1 kb):** 1D stripes drop `-59%` (`258 → 106`), while loop-level `extrusion_fraction` stratification on the 5 microcompartment-dominated capture loci remains underpowered/flat (`ext >= 0.2`, `n = 69`: `50.7%` persist vs `ext < 0.2`, `n = 493`: `54.8%` persist)

### 4. Decorrelated 3D Off-Lattice Langevin Polymer (`examples/polymer3d_bench.rs`, `1,600` Independent Cells/Condition)
- **Pure-null control:** `3` loops across `m_eff = 29,326` cells (`empirical FPR = 0.0001`), `0` stripes
- **WT (3 CTCF TADs + 6 sticky E–P pairs incl. 5 kb spacing + 3 spikes):** `100%` recall (`3/3` CTCF, `6/6` E–P), `6/6` exact-bin directional stripes (`0` in IAA), `36` total calls (`9` TP, `27` FP, `Precision = 25.0%`, `F1 = 0.400`, `1/3` spike box hit with `2` spikes rejected by filter); mechanistic attribution cleanly separates CTCF (`mean pi_ext = 0.69`, `0/3` persist in IAA) from sticky E–P (`pi_ext = 0.00` on all 6, `6/6` persist in IAA)

## Known Open Limitations
- On dense RCMC captures (`1,091` curated microcompartments), `rusty-loops` achieves higher `< 50 kb` recall (`32.7%` vs `16.7%` at 1 kb) but still trails `rusty-hiccups` in matched-K precision (`78.6%` vs `94.6%` at 1 kb; `77.5%` vs `97.4%` at 500 bp).
- On the 3D polymer testbed, `lambda` hits the upper `1.5 Mb` grid ceiling on short `250 kb` windows and `WT` still emits `27` non-truth calls (`F1 = 0.400`) under the guard-gap `tau_spatial` setting (`NULL FPR = 0.0001`).
- Genome-wide RAD21-IAA / WAPL Micro-C validation (`GSE178982` distance-matched AUROC & partial Spearman $\rho$) has not yet been run.
