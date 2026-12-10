//! Gate 3b / Gate 4 Model-Misspecification Validation:
//! True 3D off-lattice overdamped Langevin bead-spring polymer with:
//! - Semi-flexible bending stiffness (Kratky-Porod) + soft excluded-volume repulsion (non-Rouse!)
//! - Stochastic 1D cohesin loop extrusion motors stalling at oriented CTCF barriers (`>` and `<`)
//! - 3D short-range sticky enhancer-promoter microcompartment cluster (including 5 kb-spaced E-P pair!)
//! - Unphysical 1-bin technical spikes (zero 3D polymer halo)
//! - Matched WT (cohesin+) vs RAD21-IAA (cohesin-) 3D contact ensembles captured by 3D distance `r < r_c`
//!
//! No Rouse PSF, no Prony curve, and no Negative Binomial distribution are baked into the contact generator.

use std::collections::HashMap;

use rayon::prelude::*;
use rusty_loops_core::deconvolve::{DeconvolveConfig, deconvolve_chrom};
use rusty_loops_core::matrix::{BandMatrix, BinMask, ChromBundle};
use rusty_loops_core::model1d::{Model1DConfig, fit_model_1d};

const N_BEADS: usize = 600;
const RES_BP: u64 = 1_000;
const MAX_DIST: usize = 250;

// Ground-truth oriented CTCF barriers:
// Rightward-oriented `>` stalls leftward-moving legs (`tau_left`) and launches rightward stripes.
const CTCF_FWD: [usize; 3] = [80, 240, 420];
// Leftward-oriented `<` stalls rightward-moving legs (`tau_right`) and launches leftward stripes.
const CTCF_REV: [usize; 3] = [220, 390, 540];

// Ground-truth convergent CTCF extrusion loops:
const TRUE_CTCF_LOOPS: [(usize, usize); 3] = [(80, 220), (240, 390), (420, 540)];

// Ground-truth 3D sticky enhancer-promoter microcompartment anchors inside TAD 1:
// Note `145` and `150` are only 5 kb apart (clustered E-P pair that self-shadows in donut callers!).
const EP_ANCHORS: [usize; 4] = [110, 145, 150, 175];
const TRUE_EP_LOOPS: [(usize, usize); 5] = [
    (110, 145),
    (110, 150),
    (110, 175),
    (145, 175),
    (150, 175),
];

// Injected unphysical 1-bin technical spikes (zero flanking 3D polymer halo).
const SPIKES: [(usize, usize); 3] = [(40, 95), (275, 345), (460, 515)];

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Copy)]
struct Extruder {
    left: usize,
    right: usize,
    stalled_l: bool,
    stalled_r: bool,
}

fn is_ctcf_fwd(b: usize) -> bool {
    CTCF_FWD.contains(&b)
}

fn is_ctcf_rev(b: usize) -> bool {
    CTCF_REV.contains(&b)
}

fn is_ep(b: usize) -> bool {
    EP_ANCHORS.contains(&b)
}

/// Simulate independent 3D Langevin polymer trajectories and harvest 3D proximity contacts (`r < r_c`).
fn simulate_3d_contacts(
    n_trajectories: usize,
    snapshots_per_traj: usize,
    with_cohesin: bool,
    inject_spikes: bool,
    base_seed: u64,
) -> BandMatrix {
    let dt = 0.012f64;
    let noise_amp = (2.0 * dt).sqrt();
    let k_bond = 18.0f64;
    let k_bend = 1.8f64;
    let k_rep = 12.0f64;
    let k_ext = 14.0f64;
    let k_ep = 7.5f64;
    let r_ep_cut = 3.2f64;
    let r_capture2 = 1.65f64 * 1.65f64;

    let traj_maps: Vec<HashMap<(u32, u32), u32>> = (0..n_trajectories)
        .into_par_iter()
        .map(|tid| {
            let mut rng = Rng64::new(base_seed.wrapping_add((tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
            // Initialize semi-flexible 3D random walk.
            let mut pos = vec![[0.0f64; 3]; N_BEADS];
            let mut dir = [1.0, 0.0, 0.0];
            for i in 1..N_BEADS {
                let mut nx = dir[0] + 0.85 * rng.normal();
                let mut ny = dir[1] + 0.85 * rng.normal();
                let mut nz = dir[2] + 0.85 * rng.normal();
                let norm = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
                nx /= norm;
                ny /= norm;
                nz /= norm;
                dir = [nx, ny, nz];
                pos[i] = [pos[i - 1][0] + nx, pos[i - 1][1] + ny, pos[i - 1][2] + nz];
            }

            // Initialize 10 stochastic loop-extruding cohesin rings (1 per 60 kb, realistic physiological density).
            let mut extruders: Vec<Extruder> = if with_cohesin {
                (0..10)
                    .map(|_| {
                        let c = 10 + (rng.next_u64() as usize) % (N_BEADS - 20);
                        Extruder {
                            left: c,
                            right: (c + 2).min(N_BEADS - 1),
                            stalled_l: false,
                            stalled_r: false,
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let mut force = vec![[0.0f64; 3]; N_BEADS];
            let mut counts: HashMap<(u32, u32), u32> = HashMap::new();

            // Burn-in + sampling sweeps.
            let total_sweeps = 180 + snapshots_per_traj * 16;
            for sweep in 0..total_sweeps {
                // 1. Advance 1D cohesin loop extrusion every 2 Langevin steps.
                if with_cohesin && sweep % 2 == 0 {
                    for ex in &mut extruders {
                        // Stochastic unloading (mean lifetime ~140 steps -> ~140 kb processivity).
                        if rng.uniform() < 0.007 {
                            let c = 10 + (rng.next_u64() as usize) % (N_BEADS - 20);
                            ex.left = c;
                            ex.right = (c + 2).min(N_BEADS - 1);
                            ex.stalled_l = false;
                            ex.stalled_r = false;
                            continue;
                        }
                        if !ex.stalled_l && ex.left > 1 {
                            if is_ctcf_fwd(ex.left) && rng.uniform() < 0.90 {
                                ex.stalled_l = true;
                            } else {
                                ex.left -= 1;
                            }
                        } else if ex.stalled_l && rng.uniform() < 0.015 {
                            ex.stalled_l = false;
                        }
                        if !ex.stalled_r && ex.right + 1 < N_BEADS {
                            if is_ctcf_rev(ex.right) && rng.uniform() < 0.90 {
                                ex.stalled_r = true;
                            } else {
                                ex.right += 1;
                            }
                        } else if ex.stalled_r && rng.uniform() < 0.015 {
                            ex.stalled_r = false;
                        }
                    }
                }

                // 2. Compute 3D forces: backbone + Kratky-Porod bending + excluded volume + extruders + sticky E-P.
                force.fill([0.0; 3]);

                // Backbone harmonic bonds (eq length = 1.0).
                for i in 0..(N_BEADS - 1) {
                    let dx = pos[i + 1][0] - pos[i][0];
                    let dy = pos[i + 1][1] - pos[i][1];
                    let dz = pos[i + 1][2] - pos[i][2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    let fmag = k_bond * (r - 1.0) / r;
                    let fx = fmag * dx;
                    let fy = fmag * dy;
                    let fz = fmag * dz;
                    force[i][0] += fx;
                    force[i][1] += fy;
                    force[i][2] += fz;
                    force[i + 1][0] -= fx;
                    force[i + 1][1] -= fy;
                    force[i + 1][2] -= fz;
                }

                // Semi-flexible bending stiffness (2nd-neighbor alignment).
                for i in 1..(N_BEADS - 1) {
                    let bx = pos[i + 1][0] - 2.0 * pos[i][0] + pos[i - 1][0];
                    let by = pos[i + 1][1] - 2.0 * pos[i][1] + pos[i - 1][1];
                    let bz = pos[i + 1][2] - 2.0 * pos[i][2] + pos[i - 1][2];
                    force[i - 1][0] -= k_bend * bx;
                    force[i - 1][1] -= k_bend * by;
                    force[i - 1][2] -= k_bend * bz;
                    force[i][0] += 2.0 * k_bend * bx;
                    force[i][1] += 2.0 * k_bend * by;
                    force[i][2] += 2.0 * k_bend * bz;
                    force[i + 1][0] -= k_bend * bx;
                    force[i + 1][1] -= k_bend * by;
                    force[i + 1][2] -= k_bend * bz;
                }

                // Soft excluded-volume repulsion for non-bonded pairs (spatial hash or fast O(N^2) for N=600).
                for i in 0..N_BEADS {
                    let pi = pos[i];
                    for j in (i + 2)..N_BEADS {
                        let dx = pos[j][0] - pi[0];
                        if dx.abs() >= 1.0 {
                            continue;
                        }
                        let dy = pos[j][1] - pi[1];
                        if dy.abs() >= 1.0 {
                            continue;
                        }
                        let dz = pos[j][2] - pi[2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 < 1.0 && r2 > 1e-10 {
                            let r = r2.sqrt();
                            let fmag = k_rep * (1.0 - r) / r;
                            let fx = fmag * dx;
                            let fy = fmag * dy;
                            let fz = fmag * dz;
                            force[i][0] -= fx;
                            force[i][1] -= fy;
                            force[i][2] -= fz;
                            force[j][0] += fx;
                            force[j][1] += fy;
                            force[j][2] += fz;
                        }
                    }
                }

                // Cohesin 3D tether springs connecting `(ex.left, ex.right)`.
                for ex in &extruders {
                    let i = ex.left;
                    let j = ex.right;
                    let dx = pos[j][0] - pos[i][0];
                    let dy = pos[j][1] - pos[i][1];
                    let dz = pos[j][2] - pos[i][2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    if r > 0.9 {
                        let fmag = k_ext * (r - 0.9).min(4.0) / r;
                        let fx = fmag * dx;
                        let fy = fmag * dy;
                        let fz = fmag * dz;
                        force[i][0] += fx;
                        force[i][1] += fy;
                        force[i][2] += fz;
                        force[j][0] -= fx;
                        force[j][1] -= fy;
                        force[j][2] -= fz;
                    }
                }

                // Sticky 3D microcompartment enhancer-promoter attraction (active even without cohesin!).
                for ai in 0..EP_ANCHORS.len() {
                    let i = EP_ANCHORS[ai];
                    for &j in &EP_ANCHORS[(ai + 1)..] {
                        let dx = pos[j][0] - pos[i][0];
                        let dy = pos[j][1] - pos[i][1];
                        let dz = pos[j][2] - pos[i][2];
                        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                        if r > 1.05 && r < r_ep_cut {
                            let fmag = k_ep * (r_ep_cut - r) / r;
                            let fx = fmag * dx;
                            let fy = fmag * dy;
                            let fz = fmag * dz;
                            force[i][0] += fx;
                            force[i][1] += fy;
                            force[i][2] += fz;
                            force[j][0] -= fx;
                            force[j][1] -= fy;
                            force[j][2] -= fz;
                        }
                    }
                }

                // Weak spherical confinement around origin so polymer maintains realistic territory density.
                let mut com = [0.0; 3];
                for p in &pos {
                    com[0] += p[0];
                    com[1] += p[1];
                    com[2] += p[2];
                }
                com[0] /= N_BEADS as f64;
                com[1] /= N_BEADS as f64;
                com[2] /= N_BEADS as f64;

                // Overdamped Langevin update.
                for i in 0..N_BEADS {
                    for d in 0..3 {
                        let conf = -0.02 * (pos[i][d] - com[d]);
                        pos[i][d] += dt * (force[i][d] + conf) + noise_amp * rng.normal();
                    }
                }

                // 3. Record 3D proximity contacts (`r < r_capture`) on snapshot sweeps.
                if sweep >= 180 && (sweep - 180) % 16 == 0 {
                    for i in 0..N_BEADS {
                        let pi = pos[i];
                        let j_hi = (i + MAX_DIST).min(N_BEADS - 1);
                        for (j, pj) in pos.iter().enumerate().take(j_hi + 1).skip(i + 1) {
                            let dx = pj[0] - pi[0];
                            if dx * dx >= r_capture2 {
                                continue;
                            }
                            let dy = pj[1] - pi[1];
                            let dxy = dx * dx + dy * dy;
                            if dxy >= r_capture2 {
                                continue;
                            }
                            let dz = pj[2] - pi[2];
                            // Realistic Micro-C ligation capture efficiency (`p_cap = 0.08`) matching ~600k contacts / 600 kb.
                            if dxy + dz * dz < r_capture2 && rng.uniform() < 0.08 {
                                *counts.entry((i as u32, j as u32)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            counts
        })
        .collect();

    let mut merged: HashMap<(u32, u32), u32> = HashMap::new();
    for m in traj_maps {
        for (k, v) in m {
            *merged.entry(k).or_insert(0) += v;
        }
    }
    if inject_spikes {
        for &(a, b) in &SPIKES {
            *merged.entry((a as u32, b as u32)).or_insert(0) += 90;
        }
    }
    let triplets: Vec<(u32, u32, f32)> = merged
        .into_iter()
        .map(|((i, j), c)| (i, j, c as f32))
        .collect();

    BandMatrix::from_triplets(
        "chrPoly3D".into(),
        (N_BEADS as u64) * RES_BP,
        RES_BP,
        N_BEADS,
        MAX_DIST,
        &triplets,
    )
}

fn main() {
    let t0 = std::time::Instant::now();
    println!("=== Gate 3b/4: Pure-Rust 3D Off-Lattice Langevin Polymer Misspecification Benchmark ===");
    println!(
        "Simulating {} beads (600 kb @ 1 kb): 3 convergent CTCF TADs + 4-anchor 5kb-spaced sticky E-P microcompartment + 3 spikes...",
        N_BEADS
    );

    let wt_mat = simulate_3d_contacts(160, 40, true, true, 202_601);
    let iaa_mat = simulate_3d_contacts(160, 40, false, false, 202_602);
    println!(
        "3D MD finished in {:.2} s (WT nnz={}, total_contacts={:.0} | IAA nnz={}, total_contacts={:.0})",
        t0.elapsed().as_secs_f64(),
        wt_mat.nnz(),
        wt_mat.counts.iter().map(|&c| c as f64).sum::<f64>(),
        iaa_mat.nnz(),
        iaa_mat.counts.iter().map(|&c| c as f64).sum::<f64>(),
    );

    let mask = BinMask::from_valid(vec![true; N_BEADS], RES_BP);
    let wt_bundle = ChromBundle {
        matrix: wt_mat,
        mask: mask.clone(),
        coarse_cis: None,
    };
    let iaa_bundle = ChromBundle {
        matrix: iaa_mat,
        mask,
        coarse_cis: None,
    };

    let mut m_wt = fit_model_1d(&wt_bundle, &Model1DConfig::default());
    let out_wt = deconvolve_chrom(&wt_bundle.matrix, &wt_bundle.mask, &mut m_wt, &DeconvolveConfig::default());

    let mut m_iaa = fit_model_1d(&iaa_bundle, &Model1DConfig::default());
    let out_iaa = deconvolve_chrom(&iaa_bundle.matrix, &iaa_bundle.mask, &mut m_iaa, &DeconvolveConfig::default());

    // Evaluate CTCF barrier localization & directional polarity (`>` -> tau_left > tau_right, `<` -> tau_right > tau_left).
    let mut fwd_hits = 0usize;
    let mut fwd_pol_ok = 0usize;
    for &b in &CTCF_FWD {
        let lo = b.saturating_sub(4);
        let hi = (b + 4).min(m_wt.tau_left.len());
        let tl: f64 = m_wt.tau_left[lo..hi].iter().sum();
        let tr: f64 = m_wt.tau_right[lo..hi].iter().sum();
        if tl + tr > 0.05 {
            fwd_hits += 1;
            if tl >= tr {
                fwd_pol_ok += 1;
            }
        }
    }
    let mut rev_hits = 0usize;
    let mut rev_pol_ok = 0usize;
    for &b in &CTCF_REV {
        let lo = b.saturating_sub(4);
        let hi = (b + 4).min(m_wt.tau_left.len());
        let tl: f64 = m_wt.tau_left[lo..hi].iter().sum();
        let tr: f64 = m_wt.tau_right[lo..hi].iter().sum();
        if tl + tr > 0.05 {
            rev_hits += 1;
            if tr >= tl {
                rev_pol_ok += 1;
            }
        }
    }

    fn find_loop(
        loops: &[rusty_loops_core::deconvolve::BiophysicalLoop],
        a: usize,
        b: usize,
    ) -> Option<&rusty_loops_core::deconvolve::BiophysicalLoop> {
        loops
            .iter()
            .find(|l| (l.bin1 as usize).abs_diff(a) <= 3 && (l.bin2 as usize).abs_diff(b) <= 3)
    }

    let wt_bar_tot = m_wt
        .tau_left
        .iter()
        .zip(&m_wt.tau_right)
        .filter(|&(l, r)| l + r > 0.0)
        .count();
    let iaa_bar_tot = m_iaa
        .tau_left
        .iter()
        .zip(&m_iaa.tau_right)
        .filter(|&(l, r)| l + r > 0.0)
        .count();
    println!(
        "\n--- 1D Barriers & Stripes ---\n  WT barriers={} (CTCF fwd={}/3, rev={}/3, polarity={}/6) | stripes={} (R={:?}, L={:?})\n  IAA (cohesin-) barriers={} | stripes={}",
        wt_bar_tot,
        fwd_hits,
        rev_hits,
        fwd_pol_ok + rev_pol_ok,
        m_wt.active_right_stripes.len() + m_wt.active_left_stripes.len(),
        m_wt.active_right_stripes,
        m_wt.active_left_stripes,
        iaa_bar_tot,
        m_iaa.active_right_stripes.len() + m_iaa.active_left_stripes.len(),
    );

    println!("\n--- 2D Loops: Ground-Truth Recovery & Mechanistic Attribution ---");
    let mut ctcf_wt = 0usize;
    let mut ctcf_iaa = 0usize;
    let mut ctcf_ext_sum = 0.0;
    for &(a, b) in &TRUE_CTCF_LOOPS {
        let lw = find_loop(&out_wt.loops, a, b);
        let li = find_loop(&out_iaa.loops, a, b);
        if let Some(l) = lw {
            ctcf_wt += 1;
            ctcf_ext_sum += l.extrusion_fraction;
            println!(
                "  CTCF ({:3},{:3}): WT HIT (f={:.3}, pi_ext={:.2}, lrt={:.1}) | IAA={}",
                a,
                b,
                l.rel_occupancy,
                l.extrusion_fraction,
                l.lrt,
                if li.is_some() { "PERSIST" } else { "LOST" }
            );
        } else {
            println!("  CTCF ({:3},{:3}): WT MISS", a, b);
        }
        if li.is_some() {
            ctcf_iaa += 1;
        }
    }

    let mut ep_wt = 0usize;
    let mut ep_iaa = 0usize;
    let mut ep_ext_sum = 0.0;
    for &(a, b) in &TRUE_EP_LOOPS {
        let lw = find_loop(&out_wt.loops, a, b);
        let li = find_loop(&out_iaa.loops, a, b);
        if let Some(l) = lw {
            ep_wt += 1;
            ep_ext_sum += l.extrusion_fraction;
            println!(
                "  E-P  ({:3},{:3}): WT HIT (f={:.3}, pi_ext={:.2}, lrt={:.1}) | IAA={}",
                a,
                b,
                l.rel_occupancy,
                l.extrusion_fraction,
                l.lrt,
                if li.is_some() { "PERSIST" } else { "LOST" }
            );
        } else {
            println!("  E-P  ({:3},{:3}): WT MISS", a, b);
        }
        if li.is_some() {
            ep_iaa += 1;
        }
    }

    let spikes_called = SPIKES
        .iter()
        .filter(|&&(a, b)| find_loop(&out_wt.loops, a, b).is_some())
        .count();
    let fp_wt = out_wt
        .loops
        .iter()
        .filter(|l| {
            let a = l.bin1 as usize;
            let b = l.bin2 as usize;
            !TRUE_CTCF_LOOPS
                .iter()
                .chain(TRUE_EP_LOOPS.iter())
                .any(|&(ta, tb)| a.abs_diff(ta) <= 3 && b.abs_diff(tb) <= 3)
        })
        .count();

    println!(
        "\n--- Summary ---\n  WT total_loops={} (CTCF={}/3, E-P={}/5, other/FP={})\n  Spikes called={}/3 (spikes_rejected_by_filter={})\n  Mean pi_ext: CTCF={:.2} vs E-P={:.2}\n  IAA persistence: CTCF={}/3 vs E-P={}/5",
        out_wt.loops.len(),
        ctcf_wt,
        ep_wt,
        fp_wt,
        spikes_called,
        out_wt.n_spikes_rejected,
        if ctcf_wt > 0 { ctcf_ext_sum / (ctcf_wt as f64) } else { 0.0 },
        if ep_wt > 0 { ep_ext_sum / (ep_wt as f64) } else { 0.0 },
        ctcf_iaa,
        ep_iaa,
    );
    let _ = is_ep(0);
}
