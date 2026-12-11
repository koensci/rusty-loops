# Archived `v0.0.1` Deep-Dive Benchmarks (Prior to `v0.1.0` Mixed Model)

This document preserves our detailed `v0.0.1` (pure 1D+PSF) validation across depth-matched RAD21/WAPL degrons, `±10 kb` 4DN strata, and `polymer3d_bench` gates prior to the `v0.1.0` mixed-model upgrades summarized in [README.md](../README.md) and [BLOGPOST.md](../BLOGPOST.md).

All `GSE178982` comparisons below are **strictly depth-matched** via exact binomial pixel thinning (`RAD21-AID` thinned to `RAD21-UT` cis contact count at `p_keep = 0.330` at 2 kb / `0.337` at 5 kb; `WAPL-AID` thinned to `WAPL-UT` at `p_keep = 0.430` / `0.424`) with identical `--max-dist` across callers.

### 1. Depth-Matched Acute RAD21-AID & WAPL-AID Micro-C (Hsieh et al. *Nat. Genet.* 2022 `GSE178982`, `chr1–chr19`)

- **Wall time (`chr1–chr19`, `-t 8`):** `31.6 s` (`RAD21-UT` 2 kb), `28.1 s` (`RAD21-AID` 2 kb), `16.6 s` (`RAD21-UT` 5 kb), `16.0 s` (`RAD21-AID` 5 kb).
- **1D extrusion stripes (depth-matched):** collapse `-88.6%` at `2 kb` (`88 → 10`) and `-97.3%` at `5 kb` (`1,769 → 47`).
- **Cohesin-independent persistent loops (UT loops still called in `RAD21-AID`):**
  - `2 kb`: `1,499 / 10,753` (`13.9%`) vs `rusty-hiccups` `381 / 3,981` (`9.6%`).
  - `5 kb`: `1,385 / 7,496` (`18.5%`) vs `rusty-hiccups` `403 / 7,612` (`5.3%`).
- **WT-only $\pi_{\text{ext}}$ predicting cohesin loss (5-fold CV logistic regression):**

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

- **WAPL-AID shift & $P(s)$ scaling (`chr1–chr19`):**
  - `RAD21-UT` & `WAPL-UT`: canonical extrusion shoulder on `19/19` chromosomes (`98.0 kb` at 2 kb / `95.0 kb` at 5 kb; `GENOME z_1kb = 130.0` vs `123.5`, `5.0%` agreement).
  - `RAD21-AID`: `GENOME extrusion_shoulder_detected = false` (`prominence = 0.000`) at both `2 kb` and `5 kb` (`2/19` and `4/19` per-chrom weak humps).
  - `WAPL-AID`: `global_loop_scale_bp` shifts upward on `19/19` chromosomes at `2 kb` (`98.0 → 119.0 kb`, $p = 3.81 \times 10^{-6}$) and `5 kb` (`95.0 → 127.5 kb`, $p = 3.81 \times 10^{-6}$); anchored stripe $\lambda$ shifts upward at `2 kb` (`350 → 500 kb`, $p = 5.90 \times 10^{-4}$) and `5 kb` (`332.5 → 396.6 kb`, `17/19` chroms up, $p = 1.91 \times 10^{-5}$).

### 2. Orthogonal Multi-Platform Ground Truth — 4DN HFFc6 (`4DNFI32J1C6W`, `chr2 + chr17`, `±10 kb` tolerance)

| HFFc6 `1 kb` (`±10 kb`, many-to-one) | `v0.0.1` ALL (`n=14,694`) | `rusty-hiccups` ALL (`n=2,981`) | Matched-K `v0.0.1` (`top 2,981`) | Matched-K `rusty-hiccups` |
|---|---:|---:|---:|---:|
| **4DN Multi-Platform ($\ge 2$ assays)** | P=`54.3%` R=`69.2%` F1=`0.608` | P=`74.7%` R=`32.1%` F1=`0.449` | P=`83.1%` R=`33.0%` F1=`0.473` | P=`74.7%` R=`32.1%` F1=`0.449` |
| **Orthogonal CTCF ChIA-PET** | P=`27.1%` R=`74.4%` F1=`0.398` | P=`44.8%` R=`49.8%` F1=`0.472` | P=`53.9%` R=`54.2%` F1=`0.541` | P=`44.8%` R=`49.8%` F1=`0.472` |
| **Any Orthogonal Antibody** | P=`48.2%` R=`39.9%` F1=`0.436` | P=`71.8%` R=`20.5%` F1=`0.319` | P=`71.0%` R=`18.5%` F1=`0.293` | P=`71.8%` R=`20.5%` F1=`0.319` |

- At `10 kb` (`chr2+chr17`): `rusty-hiccups` outperforms `rusty-loops` (`4DN Multi >= 2` F1 = `0.512` vs `0.274`).
- Whole-genome `1 kb` scaling (ENCODE A673, 24 chroms, `1.68B` contacts, `--max-dist 2000000`): `159.6 s` wall time (`chr1` in `12.5 s`), `1.43 GB` peak footprint (`2.01 GB` max RSS).

### 3. `polymer3d_bench` `v0.0.1` Baseline (`1,600` Independent Cells/Condition)
- Pure-null: `1` loop across `m_eff = 29,326` (`FPR = 0.0000`); WT: `9/9` TP, `11` FP (`F1 = 0.621`), `0/3` spikes, `pi_ext`: `0.98` vs `0.13`; asynchronous bystander triangle: `1.000 / 1.000 / 0.000`; `35 kb` clique mean `direct_fraction = 0.703`; `5×` depth drop AbLE ratio `1.097`. *(In `v0.1.0`, WT FPs dropped to `3`, `F1 = 0.857`, pure-null `0` FPs, `pi_ext` `1.00` vs `0.05`.)*
