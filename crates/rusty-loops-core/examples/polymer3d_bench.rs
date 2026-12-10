//! Gate 3b / Gate 4 Model-Misspecification Validation:
//! Decorrelated 3D off-lattice overdamped Langevin bead-spring polymer (1 equilibrated snapshot
//! per independent cell trajectory — zero temporal snapshot autocorrelation!) with:
//! - Semi-flexible bending stiffness (Kratky-Porod) + soft excluded-volume repulsion (non-Rouse!)
//! - Stochastic 1D cohesin loop extrusion stalling at oriented CTCF barriers (`>` and `<`)
//! - 3D short-range sticky enhancer-promoter microcompartment cluster (all 6 pairs incl. 5 kb-spaced E-P!)
//! - 3 unphysical 1-bin technical spikes (zero 3D polymer halo)
//! - 4 matched 3D ensembles:
//!   1. PURE NULL (zero CTCF, zero E-P, zero spikes) -> exact empirical FPR at FDR 0.05
//!   2. WT (cohesin+ + CTCF + sticky E-P + 3 spikes) -> Precision, Recall, F1, spike rejection, polarity
//!   3. RAD21-IAA (cohesin- + sticky E-P) -> CTCF loss vs E-P persistence
//!   4. WAPL-depletion (2.8x longer processivity) -> upward fitted `lambda_bp` shift

use std::collections::HashMap;

use rayon::prelude::*;
use rusty_loops_core::deconvolve::{BiophysicalLoop, DeconvolveConfig, deconvolve_chrom};
use rusty_loops_core::hub_network::annotate_hub_network;
use rusty_loops_core::matrix::{BandMatrix, BinMask, ChromBundle};
use rusty_loops_core::model1d::{Model1DConfig, fit_model_1d};

const N_BEADS: usize = 600;
const RES_BP: u64 = 1_000;
const MAX_DIST: usize = 250;

// Tight divergent `< >` TAD boundaries (`220/224` and `390/394`, 4 kb inter-TAD spacing)
// matching Fudenberg et al. 2016 so extruders cannot leak through wide unguarded gaps.
const CTCF_FWD: [usize; 3] = [80, 224, 394];
const CTCF_REV: [usize; 3] = [220, 390, 540];
const TRUE_CTCF_LOOPS: [(usize, usize); 3] = [(80, 220), (224, 390), (394, 540)];

const EP_ANCHORS: [usize; 4] = [110, 145, 150, 175];
// All C(4, 2) = 6 sticky E-P pairs (including 5 kb-spaced (145, 150) and (110, 145)/(110, 150)!).
const TRUE_EP_LOOPS: [(usize, usize); 6] = [
    (110, 145),
    (110, 150),
    (110, 175),
    (145, 150),
    (145, 175),
    (150, 175),
];

const SPIKES: [(usize, usize); 3] = [(40, 95), (275, 345), (460, 515)];
// Gate 5a pure-bystander triangle: strong direct attraction on (290, 325) and (325, 360),
// ZERO direct attraction on (290, 360)!
const BYSTANDER_LEGS: [(usize, usize); 2] = [(290, 325), (325, 360)];
const BYSTANDER_PAIR: (usize, usize) = (290, 360);
// Well-separated 35 kb-spaced direct 3-way clique (all 3 pairs directly tethered).
const DIRECT_CLIQUE_35KB: [(usize, usize); 3] = [(430, 465), (465, 500), (430, 500)];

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

#[derive(Clone, Copy)]
struct SimOpts {
    n_cells: usize,
    with_cohesin: bool,
    with_ctcf: bool,
    with_ep: bool,
    bystander_p_active: f64,
    with_direct_clique_35kb: bool,
    inject_spikes: bool,
    p_unload: f64,
    p_capture: f64,
    base_seed: u64,
}

/// Simulate `n_cells` completely independent equilibrated 3D Langevin polymer trajectories
/// and harvest ONE snapshot per cell (zero temporal autocorrelation!).
/// Also returns exact ground-truth single-cell 3D contact fraction `p_true(i, j)` (`r < r_capture`).
fn simulate_decorrelated_3d_contacts(opts: SimOpts) -> (BandMatrix, HashMap<(u32, u32), f64>) {
    let dt = 0.015f64;
    let noise_amp = (2.0 * dt).sqrt();
    let k_bond = 18.0f64;
    let k_bend = 1.8f64;
    let k_rep = 12.0f64;
    let k_ext = 14.0f64;
    let k_ep = 8.0f64;
    let r_ep_cut = 3.2f64;
    let r_capture2 = 1.70f64 * 1.70f64;
    let n_sweeps = 500usize;

    let chunk_size = 64usize;
    let n_chunks = opts.n_cells.div_ceil(chunk_size);

    type ContactMap = HashMap<(u32, u32), u32>;
    let chunk_maps: Vec<(ContactMap, ContactMap)> = (0..n_chunks)
        .into_par_iter()
        .map(|cid| {
            let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
            let mut true_contacts: HashMap<(u32, u32), u32> = HashMap::new();
            let c_lo = cid * chunk_size;
            let c_hi = ((cid + 1) * chunk_size).min(opts.n_cells);
            let mut pos = vec![[0.0f64; 3]; N_BEADS];
            let mut force = vec![[0.0f64; 3]; N_BEADS];

            for tid in c_lo..c_hi {
                let mut rng = Rng64::new(
                    opts.base_seed
                        .wrapping_add((tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                );

                // Initialize semi-flexible 3D random walk.
                pos[0] = [0.0; 3];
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

                // Pre-equilibrate 1D cohesin extruders before 3D Langevin relaxation so extruders
                // start from their stationary 1D steady-state distribution (Fudenberg-2016 density:
                // 18 extruders on 600 kb = 33 kb mean spacing, with steric extruder-extruder blocking).
                let mut extruders: Vec<Extruder> = if opts.with_cohesin {
                    (0..18)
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

                let step_1d = |extruders: &mut [Extruder], rng: &mut Rng64| {
                    let mut occ = [0u8; N_BEADS];
                    for ex in extruders.iter() {
                        occ[ex.left] = occ[ex.left].saturating_add(1);
                        occ[ex.right] = occ[ex.right].saturating_add(1);
                    }
                    for ex in extruders.iter_mut() {
                        // Unload stochastically OR upon reaching polymer ends (prevents artificial
                        // boundary-trap super-loops at beads 0 and N_BEADS-1, matching Polychrom!).
                        if rng.uniform() < opts.p_unload
                            || ex.left <= 1
                            || ex.right + 1 >= N_BEADS
                        {
                            occ[ex.left] = occ[ex.left].saturating_sub(1);
                            occ[ex.right] = occ[ex.right].saturating_sub(1);
                            let mut c = 10 + (rng.next_u64() as usize) % (N_BEADS - 20);
                            for _ in 0..8 {
                                let cand = 10 + (rng.next_u64() as usize) % (N_BEADS - 20);
                                if occ[cand] == 0 && occ[(cand + 2).min(N_BEADS - 1)] == 0 {
                                    c = cand;
                                    break;
                                }
                            }
                            ex.left = c;
                            ex.right = (c + 2).min(N_BEADS - 1);
                            ex.stalled_l = false;
                            ex.stalled_r = false;
                            occ[ex.left] = occ[ex.left].saturating_add(1);
                            occ[ex.right] = occ[ex.right].saturating_add(1);
                            continue;
                        }
                        if !ex.stalled_l && ex.left > 1 {
                            if opts.with_ctcf && CTCF_FWD.contains(&ex.left) && rng.uniform() < 0.90 {
                                ex.stalled_l = true;
                            } else if occ[ex.left - 1] == 0 {
                                occ[ex.left] = occ[ex.left].saturating_sub(1);
                                ex.left -= 1;
                                occ[ex.left] = occ[ex.left].saturating_add(1);
                            }
                        } else if ex.stalled_l && rng.uniform() < 0.015 {
                            ex.stalled_l = false;
                        }
                        if !ex.stalled_r && ex.right + 1 < N_BEADS {
                            if opts.with_ctcf && CTCF_REV.contains(&ex.right) && rng.uniform() < 0.90 {
                                ex.stalled_r = true;
                            } else if occ[ex.right + 1] == 0 {
                                occ[ex.right] = occ[ex.right].saturating_sub(1);
                                ex.right += 1;
                                occ[ex.right] = occ[ex.right].saturating_add(1);
                            }
                        } else if ex.stalled_r && rng.uniform() < 0.015 {
                            ex.stalled_r = false;
                        }
                    }
                };
                if opts.with_cohesin {
                    for _ in 0..350 {
                        step_1d(&mut extruders, &mut rng);
                    }
                }

                // Independent per-cell fractional occupancy draws for asynchronous bystander legs.
                let leg_active = [
                    opts.bystander_p_active > 0.0 && rng.uniform() < opts.bystander_p_active,
                    opts.bystander_p_active > 0.0 && rng.uniform() < opts.bystander_p_active,
                ];

                for sweep in 0..n_sweeps {
                    if opts.with_cohesin && sweep % 4 == 0 {
                        step_1d(&mut extruders, &mut rng);
                    }
                    force.fill([0.0; 3]);

                    for i in 0..(N_BEADS - 1) {
                        let dx = pos[i + 1][0] - pos[i][0];
                        let dy = pos[i + 1][1] - pos[i][1];
                        let dz = pos[i + 1][2] - pos[i][2];
                        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                        let fmag = k_bond * (r - 1.0) / r;
                        force[i][0] += fmag * dx;
                        force[i][1] += fmag * dy;
                        force[i][2] += fmag * dz;
                        force[i + 1][0] -= fmag * dx;
                        force[i + 1][1] -= fmag * dy;
                        force[i + 1][2] -= fmag * dz;
                    }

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

                    // Excluded-volume soft repulsion.
                    for i in 0..N_BEADS {
                        let pi = pos[i];
                        for (j, pj) in pos.iter().enumerate().skip(i + 2) {
                            let dx = pj[0] - pi[0];
                            if dx.abs() >= 1.0 {
                                continue;
                            }
                            let dy = pj[1] - pi[1];
                            if dy.abs() >= 1.0 {
                                continue;
                            }
                            let dz = pj[2] - pi[2];
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 < 1.0 && r2 > 1e-10 {
                                let r = r2.sqrt();
                                let fmag = k_rep * (1.0 - r) / r;
                                force[i][0] -= fmag * dx;
                                force[i][1] -= fmag * dy;
                                force[i][2] -= fmag * dz;
                                force[j][0] += fmag * dx;
                                force[j][1] += fmag * dy;
                                force[j][2] += fmag * dz;
                            }
                        }
                    }

                    for ex in &extruders {
                        let i = ex.left;
                        let j = ex.right;
                        let dx = pos[j][0] - pos[i][0];
                        let dy = pos[j][1] - pos[i][1];
                        let dz = pos[j][2] - pos[i][2];
                        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                        if r > 0.9 {
                            let fmag = k_ext * (r - 0.9).min(4.0) / r;
                            force[i][0] += fmag * dx;
                            force[i][1] += fmag * dy;
                            force[i][2] += fmag * dz;
                            force[j][0] -= fmag * dx;
                            force[j][1] -= fmag * dy;
                            force[j][2] -= fmag * dz;
                        }
                    }

                    if opts.with_ep {
                        for ai in 0..EP_ANCHORS.len() {
                            let i = EP_ANCHORS[ai];
                            for &j in &EP_ANCHORS[(ai + 1)..] {
                                let dx = pos[j][0] - pos[i][0];
                                let dy = pos[j][1] - pos[i][1];
                                let dz = pos[j][2] - pos[i][2];
                                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                                if r > 1.05 && r < r_ep_cut {
                                    let fmag = k_ep * (r_ep_cut - r) / r;
                                    force[i][0] += fmag * dx;
                                    force[i][1] += fmag * dy;
                                    force[i][2] += fmag * dz;
                                    force[j][0] -= fmag * dx;
                                    force[j][1] -= fmag * dy;
                                    force[j][2] -= fmag * dz;
                                }
                            }
                        }
                    }

                    if opts.bystander_p_active > 0.0 {
                        // Strong direct harmonic springs ONLY on legs (290, 325) & (325, 360)
                        // (active independently per cell with probability `bystander_p_active`),
                        // ZERO direct attraction on (290, 360) -> tests transitive bystander detection!
                        for (idx, &(i, j)) in BYSTANDER_LEGS.iter().enumerate() {
                            if !leg_active[idx] {
                                continue;
                            }
                            let dx = pos[j][0] - pos[i][0];
                            let dy = pos[j][1] - pos[i][1];
                            let dz = pos[j][2] - pos[i][2];
                            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                            if r > 0.95 {
                                let fmag = 12.0 * (r - 0.95).min(4.0) / r;
                                force[i][0] += fmag * dx;
                                force[i][1] += fmag * dy;
                                force[i][2] += fmag * dz;
                                force[j][0] -= fmag * dx;
                                force[j][1] -= fmag * dy;
                                force[j][2] -= fmag * dz;
                            }
                        }
                    }

                    if opts.with_direct_clique_35kb {
                        // Well-separated 35 kb-spaced direct 3-way clique (all 3 pairs directly tethered).
                        for &(i, j) in &DIRECT_CLIQUE_35KB {
                            let dx = pos[j][0] - pos[i][0];
                            let dy = pos[j][1] - pos[i][1];
                            let dz = pos[j][2] - pos[i][2];
                            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                            if r > 1.05 && r < r_ep_cut {
                                let fmag = k_ep * (r_ep_cut - r) / r;
                                force[i][0] += fmag * dx;
                                force[i][1] += fmag * dy;
                                force[i][2] += fmag * dz;
                                force[j][0] -= fmag * dx;
                                force[j][1] -= fmag * dy;
                                force[j][2] -= fmag * dz;
                            }
                        }
                    }

                    let mut com = [0.0; 3];
                    for p in &pos {
                        com[0] += p[0];
                        com[1] += p[1];
                        com[2] += p[2];
                    }
                    com[0] /= N_BEADS as f64;
                    com[1] /= N_BEADS as f64;
                    com[2] /= N_BEADS as f64;

                    for i in 0..N_BEADS {
                        for d in 0..3 {
                            let conf = -0.02 * (pos[i][d] - com[d]);
                            pos[i][d] += dt * (force[i][d] + conf) + noise_amp * rng.normal();
                        }
                    }
                }

                // Harvest ONE independent equilibrated snapshot per cell!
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
                        if dxy + dz * dz < r_capture2 {
                            *true_contacts.entry((i as u32, j as u32)).or_insert(0) += 1;
                            if rng.uniform() < opts.p_capture {
                                *counts.entry((i as u32, j as u32)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            (counts, true_contacts)
        })
        .collect();

    let mut merged: HashMap<(u32, u32), u32> = HashMap::new();
    let mut merged_true: HashMap<(u32, u32), u32> = HashMap::new();
    for (m, mt) in chunk_maps {
        for (k, v) in m {
            *merged.entry(k).or_insert(0) += v;
        }
        for (k, v) in mt {
            *merged_true.entry(k).or_insert(0) += v;
        }
    }
    let true_frac: HashMap<(u32, u32), f64> = merged_true
        .into_iter()
        .map(|(k, v)| (k, (v as f64) / (opts.n_cells as f64)))
        .collect();
    if opts.inject_spikes {
        for &(a, b) in &SPIKES {
            *merged.entry((a as u32, b as u32)).or_insert(0) += 70;
        }
    }
    let triplets: Vec<(u32, u32, f32)> = merged
        .into_iter()
        .map(|((i, j), c)| (i, j, c as f32))
        .collect();

    (
        BandMatrix::from_triplets(
            "chrPoly3D".into(),
            (N_BEADS as u64) * RES_BP,
            RES_BP,
            N_BEADS,
            MAX_DIST,
            &triplets,
        ),
        true_frac,
    )
}

fn find_loop(loops: &[BiophysicalLoop], a: usize, b: usize) -> Option<&BiophysicalLoop> {
    loops
        .iter()
        .find(|l| (l.bin1 as usize).abs_diff(a) <= 3 && (l.bin2 as usize).abs_diff(b) <= 3)
}

fn main() {
    let t0 = std::time::Instant::now();
    let n_cells = 1_600usize;
    println!("=== Gate 3b/4: Decorrelated 3D Langevin Polymer Benchmark ({n_cells} independent cells/condition) ===");

    let (null_mat, _) = simulate_decorrelated_3d_contacts(SimOpts {
        n_cells,
        with_cohesin: false,
        with_ctcf: false,
        with_ep: false,
        bystander_p_active: 0.0,
        with_direct_clique_35kb: false,
        inject_spikes: false,
        p_unload: 0.007,
        p_capture: 0.35,
        base_seed: 202_600,
    });
    let (wt_mat, wt_true_p) = simulate_decorrelated_3d_contacts(SimOpts {
        n_cells,
        with_cohesin: true,
        with_ctcf: true,
        with_ep: true,
        bystander_p_active: 0.0,
        with_direct_clique_35kb: false,
        inject_spikes: true,
        p_unload: 0.007,
        p_capture: 0.35,
        base_seed: 202_601,
    });
    // Exact 5x depth thinning (`p_thin = 0.07 / 0.35 = 0.2`, excluding spikes) on the same WT ensemble
    // yields the exact `Binomial(true_contacts, 0.07)` marginal without duplicating 1,600 Langevin runs!
    let wt_low_mat = {
        let mut rng_thin = Rng64::new(202_699);
        let mut trips_low: Vec<(u32, u32, f32)> = Vec::new();
        for i in 0..wt_mat.n_bins {
            let (cols, cnts) = wt_mat.row_slice(i);
            for (&ju, &c) in cols.iter().zip(cnts.iter()) {
                let j = ju as usize;
                let base_c = if SPIKES.contains(&(i, j)) {
                    (c as u32).saturating_sub(70)
                } else {
                    c as u32
                };
                let mut kept = 0u32;
                for _ in 0..base_c {
                    if rng_thin.uniform() < 0.2 {
                        kept += 1;
                    }
                }
                if kept > 0 {
                    trips_low.push((i as u32, ju, kept as f32));
                }
            }
        }
        BandMatrix::from_triplets(
            "chrPoly3D".into(),
            (N_BEADS as u64) * RES_BP,
            RES_BP,
            N_BEADS,
            MAX_DIST,
            &trips_low,
        )
    };
    let (iaa_mat, _) = simulate_decorrelated_3d_contacts(SimOpts {
        n_cells,
        with_cohesin: false,
        with_ctcf: true,
        with_ep: true,
        bystander_p_active: 0.0,
        with_direct_clique_35kb: false,
        inject_spikes: false,
        p_unload: 0.007,
        p_capture: 0.35,
        base_seed: 202_602,
    });
    let (wapl_mat, _) = simulate_decorrelated_3d_contacts(SimOpts {
        n_cells,
        with_cohesin: true,
        with_ctcf: true,
        with_ep: false,
        bystander_p_active: 0.0,
        with_direct_clique_35kb: false,
        inject_spikes: false,
        p_unload: 0.0025,
        p_capture: 0.35,
        base_seed: 202_603,
    });
    let (tri_mat, _) = simulate_decorrelated_3d_contacts(SimOpts {
        n_cells,
        with_cohesin: false,
        with_ctcf: false,
        with_ep: true,
        bystander_p_active: 1.0,
        with_direct_clique_35kb: true,
        inject_spikes: false,
        p_unload: 0.007,
        p_capture: 0.35,
        base_seed: 202_604,
    });
    let (async_tri_mat, _) = simulate_decorrelated_3d_contacts(SimOpts {
        n_cells,
        with_cohesin: false,
        with_ctcf: false,
        with_ep: false,
        bystander_p_active: 0.35,
        with_direct_clique_35kb: false,
        inject_spikes: false,
        p_unload: 0.007,
        p_capture: 0.35,
        base_seed: 202_605,
    });
    println!(
        "Decorrelated 3D ensembles simulated in {:.2} s (NULL={:.0}, WT={:.0}, IAA={:.0}, WAPL={:.0} contacts)",
        t0.elapsed().as_secs_f64(),
        null_mat.counts.iter().map(|&c| c as f64).sum::<f64>(),
        wt_mat.counts.iter().map(|&c| c as f64).sum::<f64>(),
        iaa_mat.counts.iter().map(|&c| c as f64).sum::<f64>(),
        wapl_mat.counts.iter().map(|&c| c as f64).sum::<f64>(),
    );

    // Verify simulator cross-boundary TAD insulation across the two internal `< >` boundaries (222 and 392).
    let mut cross_sum = 0.0f64;
    let mut cross_n = 0usize;
    let mut intra_sum = 0.0f64;
    let mut intra_n = 0usize;
    for &bnd in &[222usize, 392usize] {
        for i in (bnd - 40)..(bnd - 2) {
            for j in (bnd + 2)..(bnd + 40) {
                cross_sum += wt_mat.get(i, j);
                cross_n += 1;
            }
        }
    }
    for &(lo, hi) in &[(100usize, 180usize), (260usize, 340usize)] {
        for i in lo..(lo + 38) {
            for j in (lo + 42)..hi {
                intra_sum += wt_mat.get(i, j);
                intra_n += 1;
            }
        }
    }
    let sim_ins_ratio = (cross_sum / cross_n.max(1) as f64) / (intra_sum / intra_n.max(1) as f64).max(1e-9);
    println!("  Simulator WT cross-boundary / intra-TAD contact ratio = {sim_ins_ratio:.3}x");

    let mask = BinMask::from_valid(vec![true; N_BEADS], RES_BP);
    let run = |mat: BandMatrix| {
        let bundle = ChromBundle {
            matrix: mat,
            mask: mask.clone(),
            coarse_cis: None,
        };
        let m = fit_model_1d(&bundle, &Model1DConfig::default());
        let out = deconvolve_chrom(&bundle.matrix, &bundle.mask, &m, &DeconvolveConfig::default());
        (bundle, m, out)
    };

    let (_b_null, m_null, out_null) = run(null_mat);
    let (_b_wt, m_wt, out_wt) = run(wt_mat);
    let (_b_wt_low, _m_wt_low, out_wt_low) = run(wt_low_mat);
    let (_b_iaa, m_iaa, out_iaa) = run(iaa_mat);
    let (_b_wapl, m_wapl, _out_wapl) = run(wapl_mat);
    let (_b_tri, _m_tri, out_tri) = run(tri_mat);
    let (b_async, m_async, out_async) = run(async_tri_mat);

    println!(
        "\n--- 1. Pure-Null Control (Zero CTCF, Zero E-P, Zero Spikes) ---\n  NULL loops={} (m_eff={}, empirical FPR={:.4}) | barriers={} | stripes={}",
        out_null.loops.len(),
        out_null.m_eff,
        (out_null.loops.len() as f64) / (out_null.m_eff.max(1) as f64),
        m_null.tau_left.iter().zip(&m_null.tau_right).filter(|&(l, r)| l + r > 0.0).count(),
        m_null.active_right_stripes.len() + m_null.active_left_stripes.len(),
    );

    // Evaluate WT CTCF barrier localization & polarity.
    let mut fwd_hits = 0usize;
    let mut fwd_pol_ok = 0usize;
    for &b in &CTCF_FWD {
        let lo = b.saturating_sub(4);
        let hi = (b + 4).min(m_wt.tau_left.len());
        let tl: f64 = m_wt.tau_left[lo..hi].iter().sum();
        let tr: f64 = m_wt.tau_right[lo..hi].iter().sum();
        if tl + tr > 0.05 {
            fwd_hits += 1;
            if tl > tr {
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
            if tr > tl {
                rev_pol_ok += 1;
            }
        }
    }

    let wt_bar_tot = m_wt.tau_left.iter().zip(&m_wt.tau_right).filter(|&(l, r)| l + r > 0.0).count();
    let iaa_bar_tot = m_iaa.tau_left.iter().zip(&m_iaa.tau_right).filter(|&(l, r)| l + r > 0.0).count();
    println!(
        "\n--- 2. 1D Barriers, Stripes & WAPL Processivity ---\n  WT  barriers={} (CTCF fwd={}/3, rev={}/3, polarity={}/6) | stripes={} (R={:?}, L={:?}) | lambda={:.0} kb\n  IAA barriers={} | stripes={}\n  WAPL lambda={:.0} kb (WT -> WAPL ratio={:.2}x)",
        wt_bar_tot,
        fwd_hits,
        rev_hits,
        fwd_pol_ok + rev_pol_ok,
        m_wt.active_right_stripes.len() + m_wt.active_left_stripes.len(),
        m_wt.active_right_stripes,
        m_wt.active_left_stripes,
        m_wt.lambda_bins * (RES_BP as f64) / 1_000.0,
        iaa_bar_tot,
        m_iaa.active_right_stripes.len() + m_iaa.active_left_stripes.len(),
        m_wapl.lambda_bins * (RES_BP as f64) / 1_000.0,
        m_wapl.lambda_bins / m_wt.lambda_bins.max(1.0),
    );

    println!("\n--- 3. 2D Loops: Ground-Truth Recovery, Precision/Recall/F1 & Mechanistic Attribution ---");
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
                a, b, l.rel_occupancy, l.extrusion_fraction, l.lrt,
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
                a, b, l.rel_occupancy, l.extrusion_fraction, l.lrt,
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
    let tp_calls = out_wt
        .loops
        .iter()
        .filter(|l| {
            let a = l.bin1 as usize;
            let b = l.bin2 as usize;
            TRUE_CTCF_LOOPS
                .iter()
                .chain(TRUE_EP_LOOPS.iter())
                .any(|&(ta, tb)| a.abs_diff(ta) <= 3 && b.abs_diff(tb) <= 3)
        })
        .count();
    let fp_calls = out_wt.loops.len() - tp_calls;
    if fp_calls > 0 {
        println!("\n--- WT False Positives Breakdown (n={fp_calls}) ---");
        let mut on_stripe = 0usize;
        let mut near_spike = 0usize;
        let mut other = 0usize;
        for l in &out_wt.loops {
            let a = l.bin1 as usize;
            let b = l.bin2 as usize;
            let is_tp = TRUE_CTCF_LOOPS
                .iter()
                .chain(TRUE_EP_LOOPS.iter())
                .any(|&(ta, tb)| a.abs_diff(ta) <= 3 && b.abs_diff(tb) <= 3);
            if is_tp {
                continue;
            }
            let is_stripe = CTCF_FWD.iter().any(|&c| a.abs_diff(c) <= 4 && b > c)
                || CTCF_REV.iter().any(|&c| b.abs_diff(c) <= 4 && a < c);
            let is_spk = SPIKES
                .iter()
                .any(|&(sa, sb)| a.abs_diff(sa) <= 4 && b.abs_diff(sb) <= 4);
            let tag = if is_spk {
                near_spike += 1;
                "SPIKE"
            } else if is_stripe {
                on_stripe += 1;
                "STRIPE"
            } else {
                other += 1;
                "OTHER"
            };
            println!(
                "  FP [{tag:6}] ({:3},{:3}) d={:3} obs={:5.0} mu0={:5.1} f={:.3} lrt={:6.1} halo={:.2} comp={}",
                a, b, b - a, l.summit_obs, l.summit_mu0, l.rel_occupancy, l.lrt, l.halo_deviance_frac, l.component_tethers
            );
        }
        println!("  FP categories: STRIPE={on_stripe}, SPIKE={near_spike}, OTHER={other}");
    }
    let n_truth = TRUE_CTCF_LOOPS.len() + TRUE_EP_LOOPS.len();
    let rec = ((ctcf_wt + ep_wt) as f64) / (n_truth as f64);
    let prec = if !out_wt.loops.is_empty() {
        (tp_calls as f64) / (out_wt.loops.len() as f64)
    } else {
        0.0
    };
    let f1 = if prec + rec > 0.0 {
        2.0 * prec * rec / (prec + rec)
    } else {
        0.0
    };

    println!(
        "\n--- Summary ---\n  WT total_loops={} (TP_calls={}, FP={}, Precision={:.1}%, Recall={:.1}%, F1={:.3}, empirical_FDR={:.1}%)\n  Ground-truth hits: CTCF={}/3, E-P={}/6 | Spikes called={}/3 (rejected={})\n  Mean pi_ext: CTCF={:.2} vs E-P={:.2}\n  IAA persistence: CTCF={}/3 vs E-P={}/6",
        out_wt.loops.len(),
        tp_calls,
        fp_calls,
        100.0 * prec,
        100.0 * rec,
        f1,
        100.0 * (1.0 - prec),
        ctcf_wt,
        ep_wt,
        spikes_called,
        out_wt.n_spikes_rejected,
        if ctcf_wt > 0 { ctcf_ext_sum / (ctcf_wt as f64) } else { 0.0 },
        if ep_wt > 0 { ep_ext_sum / (ep_wt as f64) } else { 0.0 },
        ctcf_iaa,
        ep_iaa,
    );

    // --- 4. Gate 5a: Transitive Bystander Triangles (Permanent & Async p=0.35) vs Direct Cliques ---
    println!("\n--- 4. Gate 5a: Per-Hub Polymer Network (Bystander Triangles vs Direct Cliques) ---");
    for &(a, b) in &BYSTANDER_LEGS {
        if let Some(l) = find_loop(&out_tri.loops, a, b) {
            println!(
                "  PERM DIRECT LEG ({a},{b}): direct_frac={:.3}, k={:.4}, hub_size={}",
                l.direct_fraction, l.direct_spring_k, l.hub_size
            );
        }
    }
    if let Some(l) = find_loop(&out_tri.loops, BYSTANDER_PAIR.0, BYSTANDER_PAIR.1) {
        println!(
            "  PERM BYSTANDER  ({},{}): direct_frac={:.3}, k={:.4}, hub_size={}",
            BYSTANDER_PAIR.0, BYSTANDER_PAIR.1, l.direct_fraction, l.direct_spring_k, l.hub_size
        );
    } else {
        println!(
            "  PERM BYSTANDER  ({},{}): not called as focal loop",
            BYSTANDER_PAIR.0, BYSTANDER_PAIR.1
        );
    }
    println!("  [Async bystander triangle p_active=0.35]:");
    for &(a, b) in BYSTANDER_LEGS.iter().chain(std::iter::once(&BYSTANDER_PAIR)) {
        if let Some(l) = find_loop(&out_async.loops, a, b) {
            println!(
                "    CALLED ({a},{b}): direct_frac={:.3}, k={:.4}, hub_size={}",
                l.direct_fraction, l.direct_spring_k, l.hub_size
            );
        } else {
            println!("    NOT CALLED ({a},{b})");
        }
    }
    // Also evaluate `annotate_hub_network` directly on the 3 async triangle pairs to inspect solver behavior.
    let make_probe = |a: usize, b: usize| BiophysicalLoop {
        chrom: "chrPoly3D".into(),
        start1: (a as u64) * RES_BP,
        end1: (a as u64 + 1) * RES_BP,
        start2: (b as u64) * RES_BP,
        end2: (b as u64 + 1) * RES_BP,
        bin1: a as u32,
        bin2: b as u32,
        summit_obs: 0.0,
        summit_mu0: 1.0,
        support_obs: 0.0,
        support_mu_null: 1.0,
        rel_occupancy: 1.0,
        extrusion_pred: 0.0,
        extrusion_fraction: 0.0,
        affinity_occupancy: 1.0,
        lrt: 50.0,
        p_value: 1e-10,
        q_value: 1e-8,
        halo_deviance_frac: 0.5,
        component_tethers: 1,
        abs_loop_prob: 0.0,
        direct_fraction: 0.0,
        direct_spring_k: 0.0,
        hub_size: 0,
    };
    let mut async_probes = vec![
        make_probe(BYSTANDER_LEGS[0].0, BYSTANDER_LEGS[0].1),
        make_probe(BYSTANDER_LEGS[1].0, BYSTANDER_LEGS[1].1),
        make_probe(BYSTANDER_PAIR.0, BYSTANDER_PAIR.1),
    ];
    let _ = annotate_hub_network(&b_async.matrix, &b_async.mask, &m_async, &mut async_probes);
    println!(
        "    DIRECT HUB SOLVE (async p=0.35): leg1 df={:.3} (k={:.3}) | leg2 df={:.3} (k={:.3}) | bystander df={:.3} (k={:.3})",
        async_probes[0].direct_fraction,
        async_probes[0].direct_spring_k,
        async_probes[1].direct_fraction,
        async_probes[1].direct_spring_k,
        async_probes[2].direct_fraction,
        async_probes[2].direct_spring_k,
    );

    let mut clique35_df = Vec::new();
    for &(a, b) in &DIRECT_CLIQUE_35KB {
        if let Some(l) = find_loop(&out_tri.loops, a, b) {
            clique35_df.push(l.direct_fraction);
            println!(
                "  35KB DIRECT CLIQUE ({a},{b}): direct_frac={:.3}, k={:.4}, hub_size={}",
                l.direct_fraction, l.direct_spring_k, l.hub_size
            );
        } else {
            println!("  35KB DIRECT CLIQUE ({a},{b}): not called");
        }
    }
    if !clique35_df.is_empty() {
        let mean_c35 = clique35_df.iter().sum::<f64>() / (clique35_df.len() as f64);
        println!("  Mean 35 kb direct clique direct_fraction = {mean_c35:.3}");
    }

    let mut clique_df = Vec::new();
    for &(a, b) in &TRUE_EP_LOOPS {
        if let Some(l) = find_loop(&out_tri.loops, a, b) {
            clique_df.push(l.direct_fraction);
            println!(
                "  E-P CLIQUE ({a},{b}): direct_frac={:.3}, k={:.4}, hub_size={}",
                l.direct_fraction, l.direct_spring_k, l.hub_size
            );
        }
    }
    if !clique_df.is_empty() {
        let mean_cdf = clique_df.iter().sum::<f64>() / (clique_df.len() as f64);
        println!("  Mean E-P clique direct_fraction = {mean_cdf:.3}");
    }

    // --- 5. Gate 5b: AbLE Absolute Looping Probability vs Ground-Truth Single-Cell Contact Fraction ---
    println!("\n--- 5. Gate 5b: Absolute Looping Probability Calibration & 5x Depth Invariance ---");
    let mut xs_true = Vec::new();
    let mut ys_pred = Vec::new();
    let mut cal_ratios = Vec::new();
    let mut depth_ratios = Vec::new();
    for &(a, b) in TRUE_CTCF_LOOPS.iter().chain(TRUE_EP_LOOPS.iter()) {
        // Exact single-cell ground-truth contact probability in 3x3 patch around (a, b)
        let mut p_true_max = 0.0f64;
        for da in -1isize..=1 {
            for db in -1isize..=1 {
                let ia = (a as isize + da) as u32;
                let ib = (b as isize + db) as u32;
                p_true_max = p_true_max.max(wt_true_p.get(&(ia, ib)).copied().unwrap_or(0.0));
            }
        }
        if let Some(l_hi) = find_loop(&out_wt.loops, a, b) {
            let p_lo = find_loop(&out_wt_low.loops, a, b).map(|l| l.abs_loop_prob);
            xs_true.push(p_true_max);
            ys_pred.push(l_hi.abs_loop_prob);
            if p_true_max > 1e-4 {
                cal_ratios.push(l_hi.abs_loop_prob / p_true_max);
            }
            if let Some(pl) = p_lo
                && l_hi.abs_loop_prob > 1e-4
            {
                depth_ratios.push(pl / l_hi.abs_loop_prob);
            }
            println!(
                "  ({:3},{:3}): p_true={:.3} | abs_prob(0.35)={:.3} (ratio={:.2}x) | abs_prob(0.07)={}",
                a,
                b,
                p_true_max,
                l_hi.abs_loop_prob,
                l_hi.abs_loop_prob / p_true_max.max(1e-6),
                p_lo.map_or_else(|| "MISS".into(), |v| format!("{v:.3}"))
            );
        }
    }
    if xs_true.len() >= 3 {
        let nf = xs_true.len() as f64;
        let mx = xs_true.iter().sum::<f64>() / nf;
        let my = ys_pred.iter().sum::<f64>() / nf;
        let cov: f64 = xs_true.iter().zip(&ys_pred).map(|(x, y)| (x - mx) * (y - my)).sum();
        let vx: f64 = xs_true.iter().map(|x| (x - mx).powi(2)).sum();
        let vy: f64 = ys_pred.iter().map(|y| (y - my).powi(2)).sum();
        let r = cov / (vx * vy).sqrt().max(1e-12);
        let rmse = (xs_true
            .iter()
            .zip(&ys_pred)
            .map(|(x, y)| (y - x).powi(2))
            .sum::<f64>()
            / nf)
            .sqrt();
        cal_ratios.sort_unstable_by(|a, b| a.total_cmp(b));
        let med_cal = if !cal_ratios.is_empty() {
            cal_ratios[cal_ratios.len() / 2]
        } else {
            f64::NAN
        };
        depth_ratios.sort_unstable_by(|a, b| a.total_cmp(b));
        let med_ratio = if !depth_ratios.is_empty() {
            depth_ratios[depth_ratios.len() / 2]
        } else {
            f64::NAN
        };
        println!(
            "  Pearson r(abs_loop_prob, p_true) = {r:.4} | median(pred/true) = {med_cal:.2}x | RMSE = {rmse:.4} | 5x depth median ratio = {med_ratio:.3}"
        );
    }
}
