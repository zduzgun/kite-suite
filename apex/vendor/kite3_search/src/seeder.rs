//! Analytical Solid-Angle Pocket Hotspot Detection, Cavity-Centroid Clustering,
//! Bidentate Metal-Chelation Seeding, Principal-Axis Groove Seeding, and Multi-Conformer
//! Pharmacophore 3-Clique Pose Seeder.

use apex_math::ReferenceMath;
use crate::io::MoleculeTopology;
use crate::manifold::{
    add3, cross3, dot3, eigen_sym_3x3, kabsch_align, matmul3, matvec3, norm3, rodrigues_axis_angle,
    scale3, so3_exp_map, so3_log_map, sub3, transpose3, TorsionManifold,
};
use crate::scoring::PocketHotspot;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

pub static ACTIVE_SEED_OFFSET: AtomicU64 = AtomicU64::new(0);
pub static ACTIVE_CLI_SEED: AtomicU64 = AtomicU64::new(2026);
pub static ACTIVE_ABLATION_MODE: AtomicU8 = AtomicU8::new(0);

pub fn set_cli_seed(seed: u64) {
    ACTIVE_CLI_SEED.store(seed, Ordering::Relaxed);
    if seed == 2026 {
        ACTIVE_SEED_OFFSET.store(0, Ordering::Relaxed);
    } else {
        let off = (seed ^ 2026).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ACTIVE_SEED_OFFSET.store(off, Ordering::Relaxed);
    }
}

pub fn get_cli_seed() -> u64 {
    ACTIVE_CLI_SEED.load(Ordering::Relaxed)
}

pub fn get_seed_offset() -> u64 {
    ACTIVE_SEED_OFFSET.load(Ordering::Relaxed)
}

pub fn set_ablation_mode(mode: u8) {
    ACTIVE_ABLATION_MODE.store(mode, Ordering::Relaxed);
}

pub fn get_ablation_mode() -> u8 {
    ACTIVE_ABLATION_MODE.load(Ordering::Relaxed)
}

pub fn parse_ablation_str(s: &str) -> Result<u8, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "default" | "full" => Ok(0),
        "track2-only" | "track2_only" | "track2" => Ok(1),
        "no-reranker" | "no_reranker" => Ok(2),
        "no-pb-gate" | "no_pb_gate" | "no-posebusters-gate" => Ok(3),
        "no-hotspot-seeding" | "no_hotspot_seeding" | "no-hotspots" => Ok(4),
        "no-conformer-ensemble" | "no_conformer_ensemble" | "single-conformer" => Ok(5),
        "no-buried-polar" | "no_buried_polar" => Ok(6),
        other => Err(format!("Unknown --ablation '{}'", other)),
    }
}


/// Deterministic cross-platform PRNG (Xorshift64* + Box-Muller normal) for reproducible seeding.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    pub base_seed_arg: u64,
    pub cli_seed_id: u64,
    pub cli_seed_offset: u64,
    pub initial_state: u64,
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        let cli_seed = get_cli_seed();
        let offset = get_seed_offset();
        let s = seed ^ offset;
        let init = if s == 0 { 0x9E37_79B9_7F4A_7C15 } else { s };
        Self {
            base_seed_arg: seed,
            cli_seed_id: cli_seed,
            cli_seed_offset: offset,
            initial_state: init,
            state: init,
        }
    }

    #[inline]
    pub fn initial_state(&self) -> u64 {
        self.initial_state
    }

    #[inline]
    pub fn current_state(&self) -> u64 {
        self.state
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    #[inline]
    pub fn randn(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.reference_ln()).sqrt() * (2.0 * PI * u2).reference_cos()
    }

    #[inline]
    pub fn randn3(&mut self) -> [f64; 3] {
        [self.randn(), self.randn(), self.randn()]
    }
}

#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    (angle + PI).rem_euclid(2.0 * PI) - PI
}

/// Generates quasi-uniform unit vectors on S^2 using a Fibonacci sphere lattice.
pub fn fibonacci_sphere_rays(num_rays: usize) -> Vec<[f64; 3]> {
    let n = num_rays.max(1);
    let nf = n as f64;
    let golden_angle = PI * (1.0 + 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let idx = (i as f64) + 0.5;
            let z = (1.0 - 2.0 * idx / nf).clamp(-1.0, 1.0);
            let phi = z.reference_acos();
            let theta = golden_angle * idx;
            let sin_p = phi.reference_sin();
            [theta.reference_cos() * sin_p, theta.reference_sin() * sin_p, z]
        })
        .collect()
}

const PRIMES: &[usize] = &[
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131,
];

fn radical_inverse(mut n: usize, base: usize) -> f64 {
    let mut val = 0.0_f64;
    let inv_b = 1.0 / (base as f64);
    let mut factor = inv_b;
    while n > 0 {
        let d = n % base;
        val += (d as f64) * factor;
        n /= base;
        factor *= inv_b;
    }
    val
}

/// Generates low-discrepancy quasi-random torsion angles in `[-pi, pi)^m`.
pub fn low_discrepancy_torus_angles(
    num_samples: usize,
    num_torsions: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    if num_samples == 0 || num_torsions == 0 {
        return vec![Vec::new(); num_samples];
    }
    let mut rng = DeterministicRng::new(seed);
    let shifts: Vec<f64> = (0..num_torsions).map(|_| rng.next_f64()).collect();

    (0..num_samples)
        .map(|i| {
            (0..num_torsions)
                .map(|d| {
                    let base = PRIMES[d % PRIMES.len()];
                    let u = (radical_inverse(i + 1, base) + shifts[d]).fract();
                    (2.0 * u - 1.0) * PI
                })
                .collect()
        })
        .collect()
}

/// Applies internal torsion rotations `theta` to centered reference ligand coordinates.
pub fn twist_centered_ligand(
    coords_centered: &[[f64; 3]],
    ligand: &MoleculeTopology,
    theta: &[f64],
) -> Vec<[f64; 3]> {
    let mut coords = coords_centered.to_vec();
    let n = coords.len();
    if n == 0 {
        return coords;
    }
    for (k, spec) in ligand.rotatable_bonds.iter().enumerate() {
        let angle = theta.get(k).copied().unwrap_or(0.0);
        if angle.abs() < 1e-7 {
            continue;
        }
        let u_pos = coords[spec.pivot_u];
        let v_pos = coords[spec.pivot_v];
        let bond_vec = sub3(v_pos, u_pos);
        let norm_b = norm3(bond_vec);
        if norm_b < 1e-8 {
            continue;
        }
        let axis_unit = scale3(bond_vec, 1.0 / norm_b);
        for &idx in &spec.downstream_indices {
            coords[idx] = rodrigues_axis_angle(coords[idx], u_pos, axis_unit, angle);
        }
    }
    let inv_n = 1.0 / (n as f64);
    let mut mean_c = [0.0_f64; 3];
    for &p in &coords {
        mean_c = add3(mean_c, p);
    }
    mean_c = scale3(mean_c, inv_n);
    for p in &mut coords {
        *p = sub3(*p, mean_c);
    }
    coords
}

/// Computes for each rotatable bond `k` the relative torsion rotation `theta_trans[k]`
/// that places the 4-atom dihedral `(atom_u, pivot_u, pivot_v, atom_v)` into its exact
/// extended `anti`/`trans` conformation (maximizing the 1-4 distance `||atom_u - atom_v||`).
pub fn compute_trans_torsion_offsets(
    coords_centered: &[[f64; 3]],
    ligand: &MoleculeTopology,
) -> Vec<f64> {
    let m = ligand.num_torsions();
    let mut trans_thetas = vec![0.0_f64; m];
    for (k, spec) in ligand.rotatable_bonds.iter().enumerate() {
        let a_pos = coords_centered[spec.atom_u];
        let u_pos = coords_centered[spec.pivot_u];
        let v_pos = coords_centered[spec.pivot_v];
        let d_pos = coords_centered[spec.atom_v];
        let bond_vec = sub3(v_pos, u_pos);
        let norm_b = norm3(bond_vec);
        if norm_b < 1e-8 {
            continue;
        }
        let axis_unit = scale3(bond_vec, 1.0 / norm_b);
        let mut best_ang = 0.0_f64;
        let mut max_d2 = -1.0_f64;
        for step in 0..36 {
            let ang = -PI + (step as f64) * (2.0 * PI / 36.0);
            let d_rot = rodrigues_axis_angle(d_pos, u_pos, axis_unit, ang);
            let diff = sub3(d_rot, a_pos);
            let d2 = dot3(diff, diff);
            if d2 > max_d2 {
                max_d2 = d2;
                best_ang = ang;
            }
        }
        trans_thetas[k] = wrap_angle(best_ang);
    }
    trans_thetas
}

/// Generates a library of `num_conformers` (default 24) diverse low-clash internal conformers
/// combining extended all-`trans` states, canonical rotamers, single-rotor flips, and fast
/// internal 1-4+ clash relief steps.
pub fn generate_torsion_conformers(
    ligand: &MoleculeTopology,
    num_conformers: usize,
    seed: u64,
) -> (Vec<Vec<f64>>, Vec<Vec<[f64; 3]>>) {
    generate_strain_free_torsion_ensemble(ligand, num_conformers, None, seed)
}

/// Generates a strain-free, diversity-ordered ensemble of internal torsion vectors and
/// centered 3D conformer coordinates.
pub fn generate_strain_free_torsion_ensemble(
    ligand: &MoleculeTopology,
    num_conformers: usize,
    target_rg: Option<f64>,
    seed: u64,
) -> (Vec<Vec<f64>>, Vec<Vec<[f64; 3]>>) {
    let m = ligand.num_torsions();
    let n_conf = num_conformers;
    let n_atoms = ligand.num_atoms();
    if n_conf == 0 {
        return (Vec::new(), Vec::new());
    }
    let manifold = TorsionManifold::new(ligand, false);
    if m == 0 || get_ablation_mode() == 5 {
        return (
            vec![vec![0.0_f64; m]; n_conf],
            vec![manifold.coords_centered.clone(); n_conf],
        );
    }
    if m == 0 {
        return (
            vec![Vec::new(); n_conf],
            vec![manifold.coords_centered.clone(); n_conf],
        );
    }

    let pool_size = (2 * n_conf + 8).max(32);
    let mut rng = DeterministicRng::new(seed);
    let trans_offsets = compute_trans_torsion_offsets(&manifold.coords_centered, ligand);
    let rotamer_shifts = [
        0.0,
        2.0 * PI / 3.0,
        -2.0 * PI / 3.0,
        PI / 3.0,
        -PI / 3.0,
        PI,
    ];

    let mut theta_pool: Vec<Vec<f64>> = Vec::with_capacity(pool_size);
    // Slot 0: Reference conformer from query.sdf
    theta_pool.push(vec![0.0_f64; m]);
    // Slot 1: Exact extended all-trans conformer
    theta_pool.push(trans_offsets.clone());
    // Slot 2: Alternating trans / gauche+ relative to true trans
    theta_pool.push(
        (0..m)
            .map(|k| {
                let sh = if k % 2 == 0 { 0.0 } else { 2.0 * PI / 3.0 };
                wrap_angle(trans_offsets[k] + sh)
            })
            .collect(),
    );
    // Slot 3: Alternating trans / gauche- relative to true trans
    theta_pool.push(
        (0..m)
            .map(|k| {
                let sh = if k % 2 == 0 { 0.0 } else { -2.0 * PI / 3.0 };
                wrap_angle(trans_offsets[k] + sh)
            })
            .collect(),
    );

    // Slots 4..10: Single- and double-hinge kinked all-trans conformers + single-rotor flips from reference
    let n_hinge = 6.min(pool_size.saturating_sub(theta_pool.len()));
    for h_idx in 0..n_hinge {
        if h_idx % 2 == 0 {
            let mut row = trans_offsets.clone();
            let b1 = (h_idx / 2) % m;
            row[b1] = wrap_angle(row[b1] + if (h_idx / 2) % 2 == 0 { 2.0 * PI / 3.0 } else { -2.0 * PI / 3.0 });
            theta_pool.push(row);
        } else {
            let mut row = vec![0.0_f64; m];
            let b1 = (h_idx / 2) % m;
            row[b1] = rotamer_shifts[1 + (h_idx % 5)];
            if m >= 2 {
                let b2 = (b1 + m / 2) % m;
                row[b2] = rotamer_shifts[1 + ((h_idx + 2) % 5)];
            }
            theta_pool.push(row);
        }
    }

    // Canonical rotamer combinations around trans_offsets and reference
    let n_canon = (pool_size / 2).saturating_sub(theta_pool.len()).max(4);
    for c_idx in 0..n_canon {
        if theta_pool.len() >= pool_size {
            break;
        }
        let use_trans_base = c_idx % 2 == 0;
        let row: Vec<f64> = (0..m)
            .map(|k| {
                let base = if use_trans_base { trans_offsets[k] } else { 0.0 };
                wrap_angle(base + rotamer_shifts[rng.next_usize(6)] + 0.18 * rng.randn())
            })
            .collect();
        theta_pool.push(row);
    }

    let n_sobol = pool_size.saturating_sub(theta_pool.len()).max(1);
    let mut sobol_rows = low_discrepancy_torus_angles(n_sobol, m, seed);
    theta_pool.append(&mut sobol_rows);
    theta_pool.truncate(pool_size);
    for row in &mut theta_pool {
        for v in row {
            *v = wrap_angle(*v);
        }
    }

    let eval_single = |th: &[f64], apply_rg: bool, need_grad: bool| -> (f64, f64, f64, f64, Vec<[f64; 3]>, Vec<f64>) {
        let mut q = vec![0.0_f64; 6 + m];
        q[6..].copy_from_slice(th);
        let mut coords_c = manifold.forward(&q);
        let inv_n = 1.0 / (n_atoms.max(1) as f64);
        let mut mean_c = [0.0_f64; 3];
        for &p in &coords_c {
            mean_c = add3(mean_c, p);
        }
        mean_c = scale3(mean_c, inv_n);
        for p in &mut coords_c {
            *p = sub3(*p, mean_c);
        }

        let mut atom_grads = if need_grad {
            vec![[0.0_f64; 3]; n_atoms]
        } else {
            Vec::new()
        };

        let mut clash_e = 0.0_f64;
        let mut min_d = 99.0_f64;
        for &[u, v] in &ligand.nonbonded_pairs {
            let diff = sub3(coords_c[u], coords_c[v]);
            let d = (dot3(diff, diff) + 1e-8).sqrt();
            if d < min_d {
                min_d = d;
            }
            let r_thresh = 0.80 * (ligand.vdw_radii[u] + ligand.vdw_radii[v]);
            let mut de_dd = 0.0_f64;
            if d < r_thresh {
                let p1 = r_thresh - d;
                clash_e += p1 * p1;
                de_dd -= 2.0 * p1;
            }
            if d < 2.15 {
                let p2 = 2.15 - d;
                clash_e += 15.0 * p2 * p2;
                de_dd -= 30.0 * p2;
            }
            if need_grad && de_dd != 0.0 {
                let g_vec = scale3(diff, de_dd / d);
                atom_grads[u] = add3(atom_grads[u], g_vec);
                atom_grads[v] = sub3(atom_grads[v], g_vec);
            }
        }

        let sum_r2: f64 = coords_c.iter().map(|&p| dot3(p, p)).sum();
        let rg = (sum_r2 * inv_n + 1e-6).sqrt();
        let mut rg_e = 0.0_f64;
        if apply_rg {
            if let Some(trg) = target_rg {
                if trg > 0.0 {
                    let diff_rg = rg - trg;
                    let ex = diff_rg.abs() - 0.65;
                    if ex > 0.0 {
                        rg_e = 0.25 * ex * ex;
                        if need_grad {
                            let sgn = if diff_rg >= 0.0 { 1.0 } else { -1.0 };
                            let d_rg = 0.50 * ex * sgn / (rg * (n_atoms as f64));
                            for i in 0..n_atoms {
                                atom_grads[i] = add3(atom_grads[i], scale3(coords_c[i], d_rg));
                            }
                        }
                    }
                }
            }
        }

        let grad_th = if need_grad {
            let g_q = manifold.backward_from_atom_grads(&q, &atom_grads);
            g_q[6..].to_vec()
        } else {
            Vec::new()
        };

        (clash_e, rg_e, min_d, rg, coords_c, grad_th)
    };

    let (_, _, ref_min_d, _, _, _) = eval_single(&theta_pool[0], false, false);
    let ref_clash_free = ref_min_d >= 2.00;

    let mut relaxed: Vec<(Vec<f64>, f64, f64, f64, f64, Vec<[f64; 3]>)> = theta_pool
        .into_par_iter()
        .enumerate()
        .map(|(idx, th_init)| {
            let apply_rg = idx >= 4;
            let (mut best_clash, mut best_rg_e, mut best_min_d, mut best_rg, mut best_coords, _) =
                eval_single(&th_init, apply_rg, false);
            let mut best_obj = best_clash + best_rg_e;
            let mut best_th = th_init.clone();
            if idx == 0 && ref_clash_free {
                return (best_th, best_clash, best_rg_e, best_min_d, best_rg, best_coords);
            }

            let mut curr_th = th_init;
            for step_idx in 0..10 {
                let (clash_e, rg_e, min_d, rg, coords_c, grad_th) =
                    eval_single(&curr_th, apply_rg, true);
                let obj = clash_e + rg_e;
                if obj < best_obj {
                    best_obj = obj;
                    best_clash = clash_e;
                    best_rg_e = rg_e;
                    best_min_d = min_d;
                    best_rg = rg;
                    best_coords = coords_c;
                    best_th = curr_th.clone();
                }
                if obj <= 1e-7 {
                    break;
                }
                let max_abs = grad_th
                    .iter()
                    .map(|g| g.abs())
                    .fold(1e-5_f64, f64::max);
                let step_mag = (0.34 * (1.0 - 0.05 * (step_idx as f64))) * (max_abs / 1.5).reference_tanh();
                for k in 0..m {
                    curr_th[k] = wrap_angle(curr_th[k] - step_mag * (grad_th[k] / max_abs));
                }
            }
            let (clash_e, rg_e, min_d, rg, coords_c, _) = eval_single(&curr_th, apply_rg, false);
            let obj = clash_e + rg_e;
            if obj < best_obj {
                best_clash = clash_e;
                best_rg_e = rg_e;
                best_min_d = min_d;
                best_rg = rg;
                best_coords = coords_c;
                best_th = curr_th;
            }
            (best_th, best_clash, best_rg_e, best_min_d, best_rg, best_coords)
        })
        .collect();

    let valid_indices: Vec<usize> = (0..relaxed.len())
        .filter(|&i| relaxed[i].3 >= 2.00)
        .collect();
    if valid_indices.len() < n_conf && !valid_indices.is_empty() {
        let bad_indices: Vec<usize> = (0..relaxed.len())
            .filter(|&i| relaxed[i].3 < 2.00)
            .collect();
        for (b_pos, &b_idx) in bad_indices.iter().enumerate() {
            let a_idx = valid_indices[b_pos % valid_indices.len()];
            let mut rescued_th = vec![0.0_f64; m];
            for k in 0..m {
                rescued_th[k] = wrap_angle(0.25 * relaxed[b_idx].0[k] + 0.75 * relaxed[a_idx].0[k]);
            }
            let apply_rg = b_idx >= 4;
            let (r_clash, r_rg_e, r_min_d, r_rg, r_coords, _) =
                eval_single(&rescued_th, apply_rg, false);
            if r_min_d > relaxed[b_idx].3 {
                relaxed[b_idx] = (rescued_th, r_clash, r_rg_e, r_min_d, r_rg, r_coords);
            }
        }
    }

    let mut order: Vec<usize> = (0..relaxed.len()).collect();
    order.sort_by(|&a, &b| {
        let pen_a = (2.02 - relaxed[a].3).max(0.0);
        let pen_b = (2.02 - relaxed[b].3).max(0.0);
        let sa = relaxed[a].1 + 500.0 * pen_a * pen_a + 0.5 * relaxed[a].2;
        let sb = relaxed[b].1 + 500.0 * pen_b * pen_b + 0.5 * relaxed[b].2;
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut chosen_order = Vec::with_capacity(n_conf);
    if n_conf >= 4 {
        let mut canon_slots: Vec<usize> = (1..=3)
            .filter(|&c| c < relaxed.len() && relaxed[c].3 >= 2.00)
            .collect();
        canon_slots.sort_by(|&a, &b| {
            relaxed[b]
                .4
                .partial_cmp(&relaxed[a].4)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if ref_clash_free {
            chosen_order.push(0);
        }
        for c in canon_slots {
            if !chosen_order.contains(&c) && chosen_order.len() < 4 {
                chosen_order.push(c);
            }
        }
    }
    let inv_nat = 1.0 / (n_atoms.max(1) as f64);
    for &idx in &order {
        if chosen_order.len() >= n_conf {
            break;
        }
        if chosen_order.contains(&idx) {
            continue;
        }
        let cand_c = &relaxed[idx].5;
        let is_diverse = chosen_order.iter().all(|&kept| {
            let ref_c = &relaxed[kept].5;
            let sum_sq: f64 = cand_c
                .iter()
                .zip(ref_c.iter())
                .map(|(&a, &b)| {
                    let d = sub3(a, b);
                    dot3(d, d)
                })
                .sum();
            (sum_sq * inv_nat).sqrt() >= 0.55
        });
        if is_diverse {
            chosen_order.push(idx);
        }
    }
    for idx in order {
        if chosen_order.len() >= n_conf {
            break;
        }
        if !chosen_order.contains(&idx) {
            chosen_order.push(idx);
        }
    }

    let sel_thetas = chosen_order
        .iter()
        .take(n_conf)
        .map(|&i| relaxed[i].0.clone())
        .collect();
    let sel_coords = chosen_order
        .iter()
        .take(n_conf)
        .map(|&i| relaxed[i].5.clone())
        .collect();
    (sel_thetas, sel_coords)
}

#[derive(Debug, Clone)]
pub struct PharmacophoreCliqueSeeder {
    pub distance_tolerance: f64,
    pub max_hotspots: usize,
    pub min_solid_angle_frac: f64,
    pub max_solid_angle_frac: f64,
    pub rays: Vec<[f64; 3]>,
    pub cavity_centroid: Option<[f64; 3]>,
    pub hotspot_clusters: Vec<[f64; 3]>,
    pub subpocket_centers: Vec<[f64; 3]>,
    pub subpocket_axes: Vec<[[f64; 3]; 3]>,
    pub last_hotspots: Vec<PocketHotspot>,
}

impl Default for PharmacophoreCliqueSeeder {
    fn default() -> Self {
        Self::new()
    }
}

impl PharmacophoreCliqueSeeder {
    pub fn new() -> Self {
        Self {
            distance_tolerance: 0.85,
            max_hotspots: 32,
            min_solid_angle_frac: 0.28,
            max_solid_angle_frac: 0.85,
            rays: fibonacci_sphere_rays(64),
            cavity_centroid: None,
            hotspot_clusters: Vec::new(),
            subpocket_centers: Vec::new(),
            subpocket_axes: Vec::new(),
            last_hotspots: Vec::new(),
        }
    }

    /// Partitions buried low-clash cavity grid points into `k_sub = 5` spatially separated
    /// subpocket centers (separated by >= 3.0 A where pocket volume permits) and computes
    /// the local principal groove axes at each subpocket center.
    pub fn decompose_subpockets(
        &self,
        all_cavity_pts: &[PocketHotspot],
        selected_hotspots: &[PocketHotspot],
        pocket_center: [f64; 3],
        cavity_centroid: [f64; 3],
        k_sub: usize,
    ) -> (Vec<[f64; 3]>, Vec<[[f64; 3]; 3]>) {
        let target_k = k_sub.max(1);
        let mut centers: Vec<[f64; 3]> = vec![cavity_centroid];
        if norm3(sub3(pocket_center, cavity_centroid)) >= 2.8 && centers.len() < target_k {
            centers.push(pocket_center);
        }

        let source_pts = if !all_cavity_pts.is_empty() {
            all_cavity_pts
        } else {
            selected_hotspots
        };

        for &sep_thresh in &[3.2_f64, 3.0_f64] {
            while centers.len() < target_k {
                let mut best_pt: Option<[f64; 3]> = None;
                let mut best_utility = -1.0_f64;

                for h in source_pts {
                    let min_d = centers
                        .iter()
                        .map(|&c| norm3(sub3(h.coord, c)))
                        .fold(f64::INFINITY, f64::min);
                    if min_d < sep_thresh {
                        continue;
                    }
                    let raw_pulled = add3(scale3(h.coord, 0.78), scale3(cavity_centroid, 0.22));
                    let min_d_pulled = centers
                        .iter()
                        .map(|&c| norm3(sub3(raw_pulled, c)))
                        .fold(f64::INFINITY, f64::min);
                    if min_d_pulled < 3.0 {
                        continue;
                    }
                    let spread_bonus = (min_d / 3.5).min(1.65);
                    let util = h.favorable_score.max(0.1) * (0.55 + 0.45 * spread_bonus);
                    if util > best_utility {
                        best_utility = util;
                        best_pt = Some(raw_pulled);
                    }
                }

                if let Some(pt) = best_pt {
                    centers.push(pt);
                } else {
                    break;
                }
            }
            if centers.len() >= target_k {
                break;
            }
        }

        // 1-step local Voronoi / k-means centroid refinement + local principal axes
        let mut refined_centers: Vec<[f64; 3]> = Vec::with_capacity(centers.len());
        let mut axes_list: Vec<[[f64; 3]; 3]> = Vec::with_capacity(centers.len());
        let (_, _, global_v) =
            self.compute_hotspot_principal_axes(selected_hotspots, pocket_center);

        for (idx_c, &c_init) in centers.iter().enumerate() {
            let mut sum_w = 0.0_f64;
            let mut sum_pos = [0.0_f64; 3];
            let mut local_pts: Vec<&PocketHotspot> = Vec::new();

            for h in source_pts {
                let d = norm3(sub3(h.coord, c_init));
                if d <= 3.8 {
                    let w = h.favorable_score.max(1e-3) * (-0.12 * d * d).reference_exp();
                    sum_w += w;
                    sum_pos = add3(sum_pos, scale3(h.coord, w));
                }
                if d <= 5.5 {
                    local_pts.push(h);
                }
            }

            let c_final = if idx_c == 0 || sum_w <= 1e-6 {
                c_init
            } else {
                let local_mean = scale3(sum_pos, 1.0 / sum_w);
                let cand = add3(scale3(local_mean, 0.80), scale3(cavity_centroid, 0.20));
                let sep_ok = refined_centers
                    .iter()
                    .all(|&prev| norm3(sub3(cand, prev)) >= 3.0);
                if sep_ok {
                    cand
                } else {
                    c_init
                }
            };
            refined_centers.push(c_final);

            if local_pts.len() >= 3 {
                let mut w_tot = 0.0_f64;
                let mut mean_l = [0.0_f64; 3];
                for &hp in &local_pts {
                    let w = hp.favorable_score.max(1e-4);
                    w_tot += w;
                    mean_l = add3(mean_l, scale3(hp.coord, w));
                }
                mean_l = scale3(mean_l, 1.0 / w_tot);
                let mut cov = [[0.0_f64; 3]; 3];
                for &hp in &local_pts {
                    let w = hp.favorable_score.max(1e-4) / w_tot;
                    let d = sub3(hp.coord, mean_l);
                    for r in 0..3 {
                        for c in 0..3 {
                            cov[r][c] += w * d[r] * d[c];
                        }
                    }
                }
                for r in 0..3 {
                    cov[r][r] += 1e-8;
                }
                let (_, v_loc) = eigen_sym_3x3(&cov);
                axes_list.push(v_loc);
            } else {
                axes_list.push(global_v);
            }
        }

        (refined_centers, axes_list)
    }

    pub fn compute_cavity_centroid(
        &self,
        hotspots: &[PocketHotspot],
        fallback_center: [f64; 3],
        top_k: usize,
    ) -> [f64; 3] {
        if hotspots.is_empty() {
            return fallback_center;
        }
        let mut scored: Vec<(f64, [f64; 3])> = hotspots
            .iter()
            .map(|h| {
                let burial_frac = h.solid_angle / (4.0 * PI);
                let arg = (burial_frac - 0.55) / 0.18;
                let omega_quality = (-arg * arg).reference_exp();
                let mut w = h.favorable_score * (0.50 + 0.50 * omega_quality);
                if h.is_metal_coord && norm3(sub3(h.coord, fallback_center)) > 5.5 {
                    w *= 0.20;
                }
                (w.max(1e-4), h.coord)
            })
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let k = top_k.min(scored.len()).max(1);
        let mut sum_w = 0.0_f64;
        let mut sum_c = [0.0_f64; 3];
        for &(w, c) in scored.iter().take(k) {
            sum_w += w;
            sum_c = add3(sum_c, scale3(c, w));
        }
        if sum_w <= 1e-8 {
            fallback_center
        } else {
            scale3(sum_c, 1.0 / sum_w)
        }
    }

    #[allow(dead_code)]
    fn build_hotspot_clusters(
        &self,
        hotspots: &[PocketHotspot],
        cavity_centroid: [f64; 3],
        max_clusters: usize,
    ) -> Vec<[f64; 3]> {
        let mut clusters = vec![cavity_centroid];
        if hotspots.is_empty() {
            return clusters;
        }

        let mut ranked: Vec<&PocketHotspot> = hotspots.iter().collect();
        ranked.sort_by(|a, b| {
            let sa = a.favorable_score * (0.5 + a.solid_angle / (4.0 * PI));
            let sb = b.favorable_score * (0.5 + b.solid_angle / (4.0 * PI));
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut used = vec![false; ranked.len()];
        for i in 0..ranked.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            let mut sum_w = ranked[i].favorable_score.max(1e-3);
            let mut sum_c = scale3(ranked[i].coord, sum_w);

            for j in (i + 1)..ranked.len() {
                if !used[j] && norm3(sub3(ranked[j].coord, ranked[i].coord)) <= 3.2 {
                    used[j] = true;
                    let wj = ranked[j].favorable_score.max(1e-3);
                    sum_w += wj;
                    sum_c = add3(sum_c, scale3(ranked[j].coord, wj));
                }
            }
            let raw_center = scale3(sum_c, 1.0 / sum_w);
            let inward_center = add3(scale3(raw_center, 0.70), scale3(cavity_centroid, 0.30));
            if clusters.iter().all(|&ex| norm3(sub3(inward_center, ex)) >= 1.5) {
                clusters.push(inward_center);
                if clusters.len() >= max_clusters {
                    break;
                }
            }
        }
        clusters
    }

    pub fn extract_pocket_hotspots(
        &mut self,
        receptor: &MoleculeTopology,
        pocket_center: [f64; 3],
        pocket_radius: f64,
        grid_spacing: f64,
    ) -> Vec<PocketHotspot> {
        if get_ablation_mode() == 4 {
            self.cavity_centroid = Some(pocket_center);
            self.hotspot_clusters = vec![pocket_center];
            self.subpocket_centers = vec![pocket_center];
            self.subpocket_axes.clear();
            self.last_hotspots.clear();
            return Vec::new();
        }
        let n_rec = receptor.num_atoms();
        let mut hotspots: Vec<PocketHotspot> = Vec::new();

        // Explicit high-priority metal-coordination hotspots (2.15 A)
        if receptor.is_metal.iter().any(|&m| m) {
            let non_metal_coords: Vec<[f64; 3]> = (0..n_rec)
                .filter(|&a| !receptor.is_metal[a])
                .map(|a| receptor.coords_ref[a])
                .collect();

            for m_idx in 0..n_rec {
                if !receptor.is_metal[m_idx] {
                    continue;
                }
                let m_pos = receptor.coords_ref[m_idx];
                let dist_mc = norm3(sub3(m_pos, pocket_center));
                let z = receptor.atomic_numbers[m_idx];
                let max_m_rad = if z == 11 || z == 19 {
                    pocket_radius.min(7.5)
                } else {
                    pocket_radius.min(10.0)
                };
                if dist_mc > max_m_rad {
                    continue;
                }

                let v_box = sub3(pocket_center, m_pos);
                let norm_vb = norm3(v_box);
                let v_box_u = if norm_vb > 1e-4 {
                    scale3(v_box, 1.0 / norm_vb)
                } else {
                    [1.0, 0.0, 0.0]
                };

                let mut near_sum = [0.0_f64; 3];
                let mut near_cnt = 0_usize;
                for &nm in &non_metal_coords {
                    if norm3(sub3(nm, m_pos)) < 2.85 {
                        near_sum = add3(near_sum, nm);
                        near_cnt += 1;
                    }
                }
                let u_open = if near_cnt > 0 {
                    let near_mean = scale3(near_sum, 1.0 / (near_cnt as f64));
                    let v_away = sub3(m_pos, near_mean);
                    let norm_va = norm3(v_away);
                    if norm_va > 1e-4 {
                        let comb = add3(scale3(v_box_u, 0.60), scale3(v_away, 0.40 / norm_va));
                        scale3(comb, 1.0 / norm3(comb).max(1e-6))
                    } else {
                        v_box_u
                    }
                } else {
                    v_box_u
                };

                let ref_ax = if u_open[0].abs() < 0.8 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let e1_raw = cross3(u_open, ref_ax);
                let e1 = scale3(e1_raw, 1.0 / norm3(e1_raw).max(1e-6));
                let e2 = cross3(u_open, e1);

                hotspots.push(PocketHotspot {
                    coord: add3(m_pos, scale3(u_open, 2.15)),
                    pharm_type: "DONOR",
                    solid_angle: 2.4 * PI,
                    favorable_score: 4.5,
                    is_metal_coord: true,
                });

                let cos_cone = 38.0_f64.to_radians().reference_cos();
                let sin_cone = 38.0_f64.to_radians().reference_sin();
                let mut best_cone_pt: Option<[f64; 3]> = None;
                let mut best_cone_clear = -1.0_f64;
                for &phi_c in &[0.0, 0.5 * PI, PI, 1.5 * PI] {
                    let ring_dir = add3(scale3(e1, phi_c.reference_cos()), scale3(e2, phi_c.reference_sin()));
                    let d_cone_raw = add3(scale3(u_open, cos_cone), scale3(ring_dir, sin_cone));
                    let d_cone = scale3(d_cone_raw, 1.0 / norm3(d_cone_raw).max(1e-6));
                    let pt_cone = add3(m_pos, scale3(d_cone, 2.15));
                    let min_clear = non_metal_coords
                        .iter()
                        .map(|&nm| norm3(sub3(nm, pt_cone)))
                        .fold(9.9_f64, f64::min);
                    if min_clear >= 1.95 && min_clear > best_cone_clear {
                        best_cone_clear = min_clear;
                        best_cone_pt = Some(pt_cone);
                    }
                }
                if let Some(pt_cone) = best_cone_pt {
                    hotspots.push(PocketHotspot {
                        coord: pt_cone,
                        pharm_type: "DONOR",
                        solid_angle: 2.3 * PI,
                        favorable_score: 4.2,
                        is_metal_coord: true,
                    });
                }
            }
        }

        // Scan 3D coarse lattice
        let mut candidates = Vec::new();
        let n_steps = ((2.0 * pocket_radius + 0.1) / grid_spacing).floor() as i32;
        for ix in 0..=n_steps {
            let dx = -pocket_radius + (ix as f64) * grid_spacing;
            for iy in 0..=n_steps {
                let dy = -pocket_radius + (iy as f64) * grid_spacing;
                for iz in 0..=n_steps {
                    let dz = -pocket_radius + (iz as f64) * grid_spacing;
                    if dx * dx + dy * dy + dz * dz <= pocket_radius * pocket_radius {
                        candidates.push([
                            pocket_center[0] + dx,
                            pocket_center[1] + dy,
                            pocket_center[2] + dz,
                        ]);
                    }
                }
            }
        }

        let rays = &self.rays;
        let min_sa = self.min_solid_angle_frac;
        let max_sa = self.max_solid_angle_frac;

        let lattice_hotspots: Vec<PocketHotspot> = candidates
            .into_par_iter()
            .filter_map(|pt| {
                let mut min_surf_eff = f64::INFINITY;
                for a in 0..n_rec {
                    let d = norm3(sub3(pt, receptor.coords_ref[a]));
                    let s = d - (1.75 + receptor.vdw_radii[a]);
                    let s_eff = s + if receptor.is_metal[a] { 0.65 } else { 0.0 };
                    if s_eff < min_surf_eff {
                        min_surf_eff = s_eff;
                    }
                }
                if !(-0.15..=1.60).contains(&min_surf_eff) {
                    return None;
                }

                let mut near_vecs: Vec<([f64; 3], f64)> = Vec::new();
                let mut score_donor_site = 0.0_f64;
                let mut score_acceptor_site = 0.0_f64;
                let mut score_lipo_site = 0.0_f64;

                for a in 0..n_rec {
                    let v = sub3(receptor.coords_ref[a], pt);
                    let d = norm3(v);
                    let s = d - (1.75 + receptor.vdw_radii[a]);
                    if d <= 6.5 {
                        let vu = scale3(v, 1.0 / d.max(1e-6));
                        let cos_th = (receptor.vdw_radii[a] + 0.8).reference_atan2(d.max(1.5)).reference_cos();
                        near_vecs.push((vu, cos_th));
                    }

                    let hb_arg = (s + 0.25) / 0.65;
                    let hb_win = (-hb_arg * hb_arg).reference_exp();
                    if receptor.is_acceptor[a] {
                        score_donor_site += hb_win;
                    }
                    if receptor.is_donor[a] {
                        score_acceptor_site += hb_win;
                    }
                    if receptor.is_hydrophobic[a] {
                        let lp_arg = s.max(0.0) / 1.3;
                        score_lipo_site += (-lp_arg * lp_arg).reference_exp() * 0.45;
                    }
                }

                if near_vecs.is_empty() {
                    return None;
                }

                let mut occluded = 0_usize;
                for &ray in rays {
                    if near_vecs.iter().any(|&(vu, cos_th)| dot3(ray, vu) >= cos_th) {
                        occluded += 1;
                    }
                }
                let burial_frac = (occluded as f64) / (rays.len() as f64);
                if !(min_sa..=max_sa).contains(&burial_frac) {
                    return None;
                }

                let best_score = score_donor_site
                    .max(score_acceptor_site)
                    .max(score_lipo_site);
                if best_score < 0.25 {
                    return None;
                }

                let p_type = if score_donor_site >= score_acceptor_site
                    && score_donor_site >= score_lipo_site
                {
                    "DONOR"
                } else if score_acceptor_site >= score_lipo_site {
                    "ACCEPTOR"
                } else {
                    "HYDROPHOBIC"
                };

                let b_arg = (burial_frac - 0.55) / 0.20;
                let concavity_bonus = 1.0 + burial_frac + 0.35 * (-b_arg * b_arg).reference_exp();
                Some(PocketHotspot {
                    coord: pt,
                    pharm_type: p_type,
                    solid_angle: burial_frac * 4.0 * PI,
                    favorable_score: best_score * concavity_bonus,
                    is_metal_coord: false,
                })
            })
            .collect();

        hotspots.extend(lattice_hotspots);
        hotspots.sort_by(|a, b| {
            b.favorable_score
                .partial_cmp(&a.favorable_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let all_cavity_pts = hotspots.clone();

        let mut selected: Vec<PocketHotspot> = Vec::new();
        for h in hotspots {
            let min_sep = if h.is_metal_coord { 1.25 } else { 2.0 };
            if selected
                .iter()
                .all(|s| norm3(sub3(h.coord, s.coord)) >= min_sep)
            {
                selected.push(h);
                if selected.len() >= self.max_hotspots {
                    break;
                }
            }
        }

        let cav = self.compute_cavity_centroid(&selected, pocket_center, 6);
        self.cavity_centroid = Some(cav);
        let (sub_centers, sub_axes) = self.decompose_subpockets(
            &all_cavity_pts,
            &selected,
            pocket_center,
            cav,
            5,
        );
        self.subpocket_centers = sub_centers.clone();
        self.subpocket_axes = sub_axes;
        self.hotspot_clusters = sub_centers;
        self.last_hotspots = selected.clone();
        selected
    }

    fn kabsch_seed_from_triplet(
        &self,
        p_lig: &[[f64; 3]; 3],
        q_site: &[[f64; 3]; 3],
        lig_centroid: [f64; 3],
        theta_vec: &[f64],
    ) -> Vec<f64> {
        let (_, r_world, t_world) = kabsch_align(p_lig, q_site);
        let r_vec = sub3(t_world, lig_centroid);
        let omega_vec = so3_log_map(&r_world);
        let mut q = Vec::with_capacity(6 + theta_vec.len());
        q.extend_from_slice(&r_vec);
        q.extend_from_slice(&omega_vec);
        q.extend_from_slice(theta_vec);
        q
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_metal_chelation_seeds(
        &self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        pocket_radius: f64,
        conf_coords_bank: &[Vec<[f64; 3]>],
        thetas_bank: &[Vec<f64>],
        max_metal_seeds: usize,
    ) -> Vec<Vec<f64>> {
        if max_metal_seeds == 0
            || !receptor.is_metal.iter().any(|&m| m)
            || !ligand.is_acceptor.iter().any(|&a| a)
        {
            return Vec::new();
        }

        let n_rec = receptor.num_atoms();
        let mut active_metals = Vec::new();
        for idx_m in 0..n_rec {
            if !receptor.is_metal[idx_m] {
                continue;
            }
            let d_mc = norm3(sub3(receptor.coords_ref[idx_m], pocket_center));
            let z = receptor.atomic_numbers[idx_m];
            let max_rad = if z == 11 || z == 19 {
                pocket_radius.min(7.5)
            } else {
                pocket_radius.min(10.0)
            };
            if d_mc <= max_rad {
                active_metals.push(idx_m);
            }
        }
        if active_metals.is_empty() {
            return Vec::new();
        }

        let n_lig = ligand.num_atoms();
        let inv_n = 1.0 / (n_lig.max(1) as f64);
        let mut lig_centroid = [0.0_f64; 3];
        for &p in &ligand.coords_ref {
            lig_centroid = add3(lig_centroid, p);
        }
        lig_centroid = scale3(lig_centroid, inv_n);

        let acc_indices: Vec<usize> = (0..n_lig).filter(|&i| ligand.is_acceptor[i]).collect();
        let c0 = &conf_coords_bank[0];
        let mut chelate_pairs: Vec<(f64, usize, usize)> = Vec::new();

        for (i_pos, &a1) in acc_indices.iter().enumerate() {
            for &a2 in &acc_indices[(i_pos + 1)..] {
                let d12 = norm3(sub3(c0[a1], c0[a2]));
                let td = ligand.topo_dist[a1][a2];
                if (2.10..=3.30).contains(&d12) && ((2..=4).contains(&td) || n_lig <= 6) {
                    let both_ox =
                        ligand.atomic_numbers[a1] == 8 && ligand.atomic_numbers[a2] == 8;
                    let has_oh = (ligand.atomic_numbers[a1] == 8 && ligand.is_donor[a1])
                        || (ligand.atomic_numbers[a2] == 8 && ligand.is_donor[a2]);
                    let ring_bonus = if td == 3 || td == 4 { 2.0 } else { 1.2 };
                    let ox_bonus = if both_ox { 2.5 } else { 1.0 };
                    let oh_bonus = if has_oh { 1.4 } else { 1.0 };
                    let arm = norm3(scale3(add3(c0[a1], c0[a2]), 0.5));
                    let score = ox_bonus * ring_bonus * oh_bonus * (1.0 + 0.05 * arm);
                    chelate_pairs.push((score, a1, a2));
                }
            }
        }
        chelate_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let non_metal_pts: Vec<[f64; 3]> = (0..n_rec)
            .filter(|&a| !receptor.is_metal[a])
            .map(|a| receptor.coords_ref[a])
            .collect();

        let mut metal_frames = Vec::new();
        for &m_idx in &active_metals {
            let m_pos = receptor.coords_ref[m_idx];
            let v_box = sub3(pocket_center, m_pos);
            let norm_vb = norm3(v_box);
            let v_box_u = if norm_vb > 1e-4 {
                scale3(v_box, 1.0 / norm_vb)
            } else {
                [1.0, 0.0, 0.0]
            };

            let mut near_sum = [0.0_f64; 3];
            let mut near_cnt = 0_usize;
            for &nm in &non_metal_pts {
                if norm3(sub3(nm, m_pos)) < 2.85 {
                    near_sum = add3(near_sum, nm);
                    near_cnt += 1;
                }
            }
            let u_open = if near_cnt > 0 {
                let near_mean = scale3(near_sum, 1.0 / (near_cnt as f64));
                let v_away = sub3(m_pos, near_mean);
                let norm_va = norm3(v_away);
                if norm_va > 1e-4 {
                    let comb = add3(scale3(v_box_u, 0.50), scale3(v_away, 0.50 / norm_va));
                    scale3(comb, 1.0 / norm3(comb).max(1e-6))
                } else {
                    v_box_u
                }
            } else {
                v_box_u
            };

            let ref_ax = if u_open[0].abs() < 0.8 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let e1_raw = cross3(u_open, ref_ax);
            let e1 = scale3(e1_raw, 1.0 / norm3(e1_raw).max(1e-6));
            let e2 = cross3(u_open, e1);
            metal_frames.push((m_pos, u_open, e1, e2));
        }

        let mut cand_seeds: Vec<Vec<f64>> = Vec::new();
        if !chelate_pairs.is_empty() {
            let n_confs_use = conf_coords_bank.len().min(4);
            for &(_, a1, a2) in chelate_pairs.iter().take(4) {
                for c_i in 0..n_confs_use {
                    let conf_c = &conf_coords_bank[c_i];
                    let theta_c = &thetas_bank[c_i];
                    let p1 = conf_c[a1];
                    let p2 = conf_c[a2];
                    let p_mid = scale3(add3(p1, p2), 0.5);
                    let d12 = norm3(sub3(p1, p2));
                    let h = (2.18_f64 * 2.18 - (0.5 * d12) * (0.5 * d12))
                        .max(1.40 * 1.40)
                        .sqrt();
                    let d_arm = norm3(p_mid).max(1.5);

                    for &(m_pos, u_open, e1, e2) in &metal_frames {
                        let q_mid = add3(m_pos, scale3(u_open, h));
                        let u_cav_raw = sub3(pocket_center, q_mid);
                        let u_cav_n = norm3(u_cav_raw);
                        let u_cav = if u_cav_n > 1e-4 {
                            scale3(u_cav_raw, 1.0 / u_cav_n)
                        } else {
                            u_open
                        };
                        let q3 = add3(q_mid, scale3(u_cav, d_arm));

                        for k_psi in 0..8 {
                            let psi = (k_psi as f64) * (0.25 * PI);
                            let w_dir = add3(scale3(e1, psi.reference_cos()), scale3(e2, psi.reference_sin()));
                            let q1 = add3(q_mid, scale3(w_dir, 0.5 * d12));
                            let q2 = sub3(q_mid, scale3(w_dir, 0.5 * d12));
                            let p_tri = [p1, p2, [0.0, 0.0, 0.0]];
                            let q_tri = [q1, q2, q3];
                            cand_seeds.push(self.kabsch_seed_from_triplet(
                                &p_tri,
                                &q_tri,
                                lig_centroid,
                                theta_c,
                            ));
                        }
                    }
                }
            }
        } else {
            let conf_c = &conf_coords_bank[0];
            let theta_c = &thetas_bank[0];
            for &a1 in acc_indices.iter().take(3) {
                let p1 = conf_c[a1];
                for &(m_pos, u_open, _, _) in &metal_frames {
                    let q1 = add3(m_pos, scale3(u_open, 2.15));
                    for psi_i in 0..4 {
                        let omega_s = scale3(u_open, (psi_i as f64) * 0.5 * PI);
                        let r_seed = if psi_i > 0 {
                            let r_m = so3_exp_map(omega_s);
                            sub3(sub3(q1, matvec3(&r_m, p1)), lig_centroid)
                        } else {
                            sub3(sub3(q1, p1), lig_centroid)
                        };
                        let mut q = Vec::with_capacity(6 + theta_c.len());
                        q.extend_from_slice(&r_seed);
                        q.extend_from_slice(&omega_s);
                        q.extend_from_slice(theta_c);
                        cand_seeds.push(q);
                    }
                }
            }
        }

        if cand_seeds.len() <= max_metal_seeds {
            return cand_seeds;
        }

        let fk = TorsionManifold::new(ligand, false);
        let mut ranked: Vec<(f64, usize)> = cand_seeds
            .par_iter()
            .enumerate()
            .map(|(idx, q_seed)| {
                let pose = fk.forward(q_seed);
                let mut clash = 0.0_f64;
                let mut contact = 0.0_f64;
                for i in 0..n_lig {
                    let rl = ligand.vdw_radii[i];
                    for a in 0..n_rec {
                        if receptor.is_metal[a] {
                            continue;
                        }
                        let d = norm3(sub3(pose[i], receptor.coords_ref[a]));
                        let ds = d - (rl + receptor.vdw_radii[a]);
                        if ds < -0.45 {
                            let p = -0.45 - ds;
                            clash += p * p;
                        }
                        if d < 6.0 {
                            let arg = ds / 0.85;
                            contact += (-arg * arg).reference_exp();
                        }
                    }
                }
                (clash - 0.35 * contact, idx)
            })
            .collect();

        ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        ranked
            .into_iter()
            .take(max_metal_seeds)
            .map(|(_, i)| cand_seeds[i].clone())
            .collect()
    }

    pub fn generate_clique_seeds(
        &mut self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        num_seeds: usize,
        pocket_radius: f64,
        use_dihedral_ensemble: bool,
        reuse_cached_hotspots: bool,
    ) -> Vec<Vec<f64>> {
        let m = ligand.num_torsions();
        let n_lig = ligand.num_atoms();
        let inv_n = 1.0 / (n_lig.max(1) as f64);
        let mut lig_centroid = [0.0_f64; 3];
        for &p in &ligand.coords_ref {
            lig_centroid = add3(lig_centroid, p);
        }
        lig_centroid = scale3(lig_centroid, inv_n);
        let lig_centered: Vec<[f64; 3]> = ligand
            .coords_ref
            .iter()
            .map(|&p| sub3(p, lig_centroid))
            .collect();

        let hotspots = if reuse_cached_hotspots && self.cavity_centroid.is_some() {
            self.last_hotspots.clone()
        } else {
            self.extract_pocket_hotspots(receptor, pocket_center, pocket_radius, 1.5)
        };

        let cavity_centroid = self.cavity_centroid.unwrap_or(pocket_center);
        let cluster_centers = if !self.subpocket_centers.is_empty() {
            self.subpocket_centers.clone()
        } else if !self.hotspot_clusters.is_empty() {
            self.hotspot_clusters.clone()
        } else {
            vec![cavity_centroid]
        };
        let sub_axes = if self.subpocket_axes.len() == cluster_centers.len() {
            self.subpocket_axes.clone()
        } else {
            let (_, _, v_global) = self.compute_hotspot_principal_axes(&hotspots, cavity_centroid);
            vec![v_global; cluster_centers.len()]
        };

        let n_slice1_target = ((0.35 * (num_seeds as f64)).round() as usize).min(num_seeds);
        let n_slice2_target = ((0.40 * (num_seeds as f64)).round() as usize).min(num_seeds);
        let n_slice3_target = num_seeds.saturating_sub(n_slice1_target + n_slice2_target);

        let mut lig_features: Vec<(usize, &'static str)> = Vec::new();
        for i in 0..n_lig {
            if ligand.is_donor[i] {
                lig_features.push((i, "DONOR"));
            } else if ligand.is_acceptor[i] {
                lig_features.push((i, "ACCEPTOR"));
            } else if ligand.is_hydrophobic[i] {
                lig_features.push((i, "HYDROPHOBIC"));
            }
        }

        let mut per_atom_matches: Vec<Vec<(usize, usize)>> = Vec::with_capacity(lig_features.len());
        for &(a_idx, a_type) in &lig_features {
            let mut matches = Vec::new();
            for (p_idx, h) in hotspots.iter().enumerate() {
                if a_type == h.pharm_type || (h.is_metal_coord && ligand.is_acceptor[a_idx]) {
                    matches.push((a_idx, p_idx));
                }
            }
            if !matches.is_empty() {
                per_atom_matches.push(matches);
            }
        }
        let mut balanced_nodes: Vec<(usize, usize)> = Vec::with_capacity(112);
        let mut round_idx = 0_usize;
        while balanced_nodes.len() < 112 {
            let mut added = false;
            for m_list in &per_atom_matches {
                if round_idx < m_list.len() {
                    balanced_nodes.push(m_list[round_idx]);
                    added = true;
                    if balanced_nodes.len() >= 112 {
                        break;
                    }
                }
            }
            if !added {
                break;
            }
            round_idx += 1;
        }

        let mut q_list: Vec<Vec<f64>> = Vec::with_capacity(num_seeds);
        let torsion_bank: Vec<Vec<f64>>;
        let conf_bank_for_s2: Vec<Vec<[f64; 3]>>;
        let conf_bank_for_metal: Vec<Vec<[f64; 3]>>;
        let theta_bank_for_metal: Vec<Vec<f64>>;

        if !use_dihedral_ensemble {
            // Track A: Reference + Low-Strain Conformers + Sobol/Halton torus angles
            let sobol_thetas = if get_ablation_mode() == 5 { vec![vec![0.0_f64; m]; (num_seeds + 16).max(32)] } else { low_discrepancy_torus_angles((num_seeds + 16).max(32), m, 2026) };
            let (tc_thetas, tc_coords) = generate_torsion_conformers(ligand, 24, 2026);
            if n_slice1_target > 0 && hotspots.len() >= 3 && balanced_nodes.len() >= 3 {
                let nodes_a = &balanced_nodes;
                let n_nodes = nodes_a.len();
                if n_nodes >= 3 {
                    let mut adj = vec![vec![false; n_nodes]; n_nodes];
                    for u in 0..n_nodes {
                        for v in (u + 1)..n_nodes {
                            let dl = norm3(sub3(lig_centered[nodes_a[u].0], lig_centered[nodes_a[v].0]));
                            let ds = norm3(sub3(hotspots[nodes_a[u].1].coord, hotspots[nodes_a[v].1].coord));
                            if (dl - ds).abs() <= self.distance_tolerance && dl >= 2.2 && ds >= 2.2 {
                                adj[u][v] = true;
                                adj[v][u] = true;
                            }
                        }
                    }

                    let mut triplets: Vec<(f64, usize, usize, usize)> = Vec::new();
                    for u in 0..n_nodes {
                        for v in (u + 1)..n_nodes {
                            if !adj[u][v] {
                                continue;
                            }
                            for w in (v + 1)..n_nodes {
                                if adj[u][w] && adj[v][w] {
                                    let (au, pu) = nodes_a[u];
                                    let (av, pv) = nodes_a[v];
                                    let (aw, pw) = nodes_a[w];
                                    if au != av && au != aw && av != aw && pu != pv && pu != pw && pv != pw {
                                        let tc = scale3(
                                            add3(
                                                add3(hotspots[pu].coord, hotspots[pv].coord),
                                                hotspots[pw].coord,
                                            ),
                                            1.0 / 3.0,
                                        );
                                        let min_sub_d = cluster_centers
                                            .iter()
                                            .map(|&sc| norm3(sub3(tc, sc)))
                                            .fold(norm3(sub3(tc, cavity_centroid)), f64::min);
                                        let dc = min_sub_d / 5.5;
                                        let cav_bonus = (-dc * dc).reference_exp();
                                        let score = (hotspots[pu].favorable_score
                                            + hotspots[pv].favorable_score
                                            + hotspots[pw].favorable_score)
                                            * (1.0 + 0.30 * cav_bonus);
                                        triplets.push((score, u, v, w));
                                    }
                                }
                            }
                        }
                    }

                    triplets.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    if !triplets.is_empty() {
                        let pre_u = triplets.len().min(96);
                        let mut reranked_triplets: Vec<(f64, usize, usize, usize)> =
                            Vec::with_capacity(pre_u);
                        for &(base_sc, u, v, w) in &triplets[..pre_u] {
                            let p_ref = [
                                lig_centered[nodes_a[u].0],
                                lig_centered[nodes_a[v].0],
                                lig_centered[nodes_a[w].0],
                            ];
                            let q_site = [
                                hotspots[nodes_a[u].1].coord,
                                hotspots[nodes_a[v].1].coord,
                                hotspots[nodes_a[w].1].coord,
                            ];
                            let (_, _, t_world) = kabsch_align(&p_ref, &q_site);
                            let d_com = norm3(sub3(t_world, pocket_center))
                                .min(norm3(sub3(t_world, cavity_centroid)));
                            let com_arg = d_com / 3.0;
                            let com_bonus = (-com_arg * com_arg).reference_exp();
                            reranked_triplets.push((base_sc * (0.30 + 0.70 * com_bonus), u, v, w));
                        }
                        reranked_triplets
                            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                        let max_u = reranked_triplets.len().min((n_slice1_target / 2).max(12));
                        let top_c = &reranked_triplets[..max_u];
                        let theta_zero = vec![0.0_f64; m];
                        for &(_, u, v, w) in top_c {
                            if q_list.len() >= n_slice1_target {
                                break;
                            }
                            let p_ref = [
                                lig_centered[nodes_a[u].0],
                                lig_centered[nodes_a[v].0],
                                lig_centered[nodes_a[w].0],
                            ];
                            let q_site = [
                                hotspots[nodes_a[u].1].coord,
                                hotspots[nodes_a[v].1].coord,
                                hotspots[nodes_a[w].1].coord,
                            ];
                            q_list.push(self.kabsch_seed_from_triplet(
                                &p_ref,
                                &q_site,
                                lig_centroid,
                                &theta_zero,
                            ));
                        }

                        let mut var_idx = 0_usize;
                        while q_list.len() < n_slice1_target {
                            let (_, u, v, w) = top_c[var_idx % top_c.len()];
                            let (au, pu) = nodes_a[u];
                            let (av, pv) = nodes_a[v];
                            let (aw, pw) = nodes_a[w];
                            let q_site = [
                                hotspots[pu].coord,
                                hotspots[pv].coord,
                                hotspots[pw].coord,
                            ];
                            let (p_tw, th_var) = if m > 0 {
                                if var_idx % 2 == 0 && !tc_thetas.is_empty() {
                                    let c_idx = (1 + var_idx / 2) % tc_thetas.len();
                                    let tw = &tc_coords[c_idx];
                                    ([tw[au], tw[av], tw[aw]], tc_thetas[c_idx].as_slice())
                                } else {
                                    let th = &sobol_thetas[var_idx % sobol_thetas.len()];
                                    let tw = twist_centered_ligand(&lig_centered, ligand, th);
                                    ([tw[au], tw[av], tw[aw]], th.as_slice())
                                }
                            } else {
                                (
                                    [lig_centered[au], lig_centered[av], lig_centered[aw]],
                                    &[][..],
                                )
                            };
                            q_list.push(self.kabsch_seed_from_triplet(
                                &p_tw,
                                &q_site,
                                lig_centroid,
                                th_var,
                            ));
                            var_idx += 1;
                        }
                    }
                }
            }
            let mut cm = Vec::new();
            let mut tm = Vec::new();
            for c_i in 0..tc_coords.len().min(6) {
                cm.push(tc_coords[c_i].clone());
                tm.push(tc_thetas[c_i].clone());
            }
            if cm.is_empty() {
                cm.push(lig_centered.clone());
                tm.push(vec![0.0_f64; m]);
            }
            conf_bank_for_metal = cm;
            theta_bank_for_metal = tm;
            conf_bank_for_s2 = if !tc_coords.is_empty() {
                tc_coords
            } else {
                vec![lig_centered.clone()]
            };
            let mut combined_bank = Vec::with_capacity(tc_thetas.len() + sobol_thetas.len());
            let max_len = tc_thetas.len().max(sobol_thetas.len());
            for i in 0..max_len {
                if i < tc_thetas.len() {
                    combined_bank.push(tc_thetas[i].clone());
                }
                if i < sobol_thetas.len() {
                    combined_bank.push(sobol_thetas[i].clone());
                }
            }
            torsion_bank = if combined_bank.is_empty() {
                vec![vec![0.0_f64; m]]
            } else {
                combined_bank
            };
        } else {
            // Track B: Canonical Dihedral Ensemble + Multi-Conformer 3-Clique Seeding
            let ref_rg = (lig_centered.iter().map(|&p| dot3(p, p)).sum::<f64>() * inv_n + 1e-6).sqrt();
            let target_rg = if hotspots.len() >= 3 {
                let inv_h = 1.0 / (hotspots.len() as f64);
                let mut h_mean = [0.0_f64; 3];
                for h in &hotspots {
                    h_mean = add3(h_mean, h.coord);
                }
                h_mean = scale3(h_mean, inv_h);
                let hs_rg = (hotspots
                    .iter()
                    .map(|h| {
                        let d = sub3(h.coord, h_mean);
                        dot3(d, d)
                    })
                    .sum::<f64>()
                    * inv_h
                    + 1e-6)
                    .sqrt();
                Some((0.65 * hs_rg + 0.35 * ref_rg).clamp(0.70 * ref_rg, 1.45 * ref_rg))
            } else {
                None
            };

            let (sf_thetas, sf_coords) = generate_strain_free_torsion_ensemble(
                ligand,
                (num_seeds + 16).max(32),
                target_rg,
                2026,
            );

            if n_slice1_target > 0 && hotspots.len() >= 3 && balanced_nodes.len() >= 3 {
                let nodes = &balanced_nodes;
                let n_nodes = nodes.len();
                if n_nodes >= 3 {
                    let num_clique_confs = if m > 0 { sf_coords.len().min(6) } else { 1 };
                    let mut triplets: Vec<(f64, usize, usize, usize, usize)> = Vec::new();

                    for conf_idx in 0..num_clique_confs {
                        let conf_c = if m > 0 {
                            &sf_coords[conf_idx]
                        } else {
                            &lig_centered
                        };
                        let mut adj = vec![vec![false; n_nodes]; n_nodes];
                        let mut d_lig = vec![vec![0.0_f64; n_nodes]; n_nodes];
                        let mut d_site = vec![vec![0.0_f64; n_nodes]; n_nodes];
                        for u in 0..n_nodes {
                            for v in (u + 1)..n_nodes {
                                let dl = norm3(sub3(conf_c[nodes[u].0], conf_c[nodes[v].0]));
                                let ds = norm3(sub3(
                                    hotspots[nodes[u].1].coord,
                                    hotspots[nodes[v].1].coord,
                                ));
                                d_lig[u][v] = dl;
                                d_site[u][v] = ds;
                                if (dl - ds).abs() <= self.distance_tolerance && dl >= 2.2 && ds >= 2.2
                                {
                                    adj[u][v] = true;
                                    adj[v][u] = true;
                                }
                            }
                        }

                        for u in 0..n_nodes {
                            for v in (u + 1)..n_nodes {
                                if !adj[u][v] {
                                    continue;
                                }
                                for w in (v + 1)..n_nodes {
                                    if adj[u][w] && adj[v][w] {
                                        let (au, pu) = nodes[u];
                                        let (av, pv) = nodes[v];
                                        let (aw, pw) = nodes[w];
                                        if au != av && au != aw && av != aw && pu != pv && pu != pw && pv != pw {
                                            let tc = scale3(
                                                add3(
                                                    add3(hotspots[pu].coord, hotspots[pv].coord),
                                                    hotspots[pw].coord,
                                                ),
                                                1.0 / 3.0,
                                            );
                                            let min_sub_d = cluster_centers
                                                .iter()
                                                .map(|&sc| norm3(sub3(tc, sc)))
                                                .fold(norm3(sub3(tc, cavity_centroid)), f64::min);
                                            let dc = min_sub_d / 5.5;
                                            let cav_bonus = (-dc * dc).reference_exp();
                                            let dist_err = ((d_lig[u][v] - d_site[u][v]).abs()
                                                + (d_lig[u][w] - d_site[u][w]).abs()
                                                + (d_lig[v][w] - d_site[v][w]).abs())
                                                / 3.0;
                                            let g_arg = dist_err / self.distance_tolerance.max(0.25);
                                            let geom_bonus = (-g_arg * g_arg).reference_exp();
                                            let score = (hotspots[pu].favorable_score
                                                + hotspots[pv].favorable_score
                                                + hotspots[pw].favorable_score)
                                                * (1.0 + 0.30 * cav_bonus)
                                                * (0.85 + 0.15 * geom_bonus);
                                            triplets.push((score, conf_idx, u, v, w));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    triplets.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    if !triplets.is_empty() {
                        let pre_u = triplets.len().min(120);
                        let mut reranked_triplets: Vec<(f64, usize, usize, usize, usize)> =
                            Vec::with_capacity(pre_u);
                        for &(base_sc, conf_idx, u, v, w) in &triplets[..pre_u] {
                            let (au, pu) = nodes[u];
                            let (av, pv) = nodes[v];
                            let (aw, pw) = nodes[w];
                            let conf_c = if m > 0 {
                                &sf_coords[conf_idx]
                            } else {
                                &lig_centered
                            };
                            let p_conf = [conf_c[au], conf_c[av], conf_c[aw]];
                            let q_site = [hotspots[pu].coord, hotspots[pv].coord, hotspots[pw].coord];
                            let (_, _, t_world) = kabsch_align(&p_conf, &q_site);
                            let d_com = norm3(sub3(t_world, pocket_center))
                                .min(norm3(sub3(t_world, cavity_centroid)));
                            let com_arg = d_com / 3.0;
                            let com_bonus = (-com_arg * com_arg).reference_exp();
                            reranked_triplets.push((
                                base_sc * (0.30 + 0.70 * com_bonus),
                                conf_idx,
                                u,
                                v,
                                w,
                            ));
                        }
                        reranked_triplets
                            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                        let max_u = reranked_triplets.len().min((n_slice1_target / 2).max(12));
                        let top_c = &reranked_triplets[..max_u];
                        for &(_, conf_idx, u, v, w) in top_c {
                            if q_list.len() >= n_slice1_target {
                                break;
                            }
                            let (au, pu) = nodes[u];
                            let (av, pv) = nodes[v];
                            let (aw, pw) = nodes[w];
                            let conf_c = if m > 0 {
                                &sf_coords[conf_idx]
                            } else {
                                &lig_centered
                            };
                            let p_conf = [conf_c[au], conf_c[av], conf_c[aw]];
                            let q_site = [hotspots[pu].coord, hotspots[pv].coord, hotspots[pw].coord];
                            let th_c = if m > 0 { &sf_thetas[conf_idx][..] } else { &[][..] };
                            q_list.push(self.kabsch_seed_from_triplet(
                                &p_conf,
                                &q_site,
                                lig_centroid,
                                th_c,
                            ));
                        }

                        let mut var_idx = 0_usize;
                        while q_list.len() < n_slice1_target {
                            let (_, _, u, v, w) = top_c[var_idx % top_c.len()];
                            let (au, pu) = nodes[u];
                            let (av, pv) = nodes[v];
                            let (aw, pw) = nodes[w];
                            let q_site = [hotspots[pu].coord, hotspots[pv].coord, hotspots[pw].coord];
                            if m > 0 {
                                let ens_idx = (num_clique_confs + var_idx) % sf_thetas.len();
                                let tw = &sf_coords[ens_idx];
                                let p_tw = [tw[au], tw[av], tw[aw]];
                                q_list.push(self.kabsch_seed_from_triplet(
                                    &p_tw,
                                    &q_site,
                                    lig_centroid,
                                    &sf_thetas[ens_idx],
                                ));
                            } else {
                                let p_tw = [lig_centered[au], lig_centered[av], lig_centered[aw]];
                                q_list.push(self.kabsch_seed_from_triplet(
                                    &p_tw,
                                    &q_site,
                                    lig_centroid,
                                    &[],
                                ));
                            }
                            var_idx += 1;
                        }
                    }
                }
            }
            conf_bank_for_metal = if m > 0 {
                sf_coords.clone()
            } else {
                vec![lig_centered.clone()]
            };
            conf_bank_for_s2 = if m > 0 && !sf_coords.is_empty() {
                sf_coords
            } else {
                vec![lig_centered.clone()]
            };
            theta_bank_for_metal = sf_thetas.clone();
            torsion_bank = sf_thetas;
        }

        // Slice 2 (40%): Multi-Subpocket Groove Axis Alignment + 24 Fibonacci SO(3) Orientations
        let mut n_after_slice2 = (num_seeds.saturating_sub(n_slice3_target))
            .min(q_list.len() + n_slice2_target);
        n_after_slice2 = n_after_slice2.max(n_slice1_target + n_slice2_target).min(num_seeds);
        let n_slice2_actual = n_after_slice2.saturating_sub(q_list.len()).max(1);
        let fib_axes_24 = fibonacci_sphere_rays(24);
        let sobol_pos_s2 = low_discrepancy_torus_angles(n_slice2_actual.max(24), 3, 202602);
        let golden_conj = 0.618_033_988_749_894_9_f64;

        let n_groove_s2 = (n_slice2_actual / 3).min(cluster_centers.len() * 4);
        let sign_pairs: [(f64, f64); 4] = [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];
        let bridge_alphas: [f64; 4] = [0.0, 0.35, 0.65, 1.0];

        let mut s2_idx = 0_usize;
        while q_list.len() < n_after_slice2 {
            let sub_i = s2_idx % cluster_centers.len();
            let raw_sub_center = cluster_centers[sub_i];
            let cl_center = if sub_i == 0 && s2_idx < cluster_centers.len() {
                raw_sub_center
            } else {
                let alpha_b = bridge_alphas[(s2_idx / cluster_centers.len().max(1)) % 4];
                add3(
                    scale3(pocket_center, 1.0 - alpha_b),
                    scale3(raw_sub_center, alpha_b),
                )
            };
            let cl_r = sub3(cl_center, lig_centroid);
            let mut q = Vec::with_capacity(6 + m);
            if s2_idx == 0 {
                q.extend_from_slice(&cl_r);
                q.extend_from_slice(&[0.0, 0.0, 0.0]);
                q.resize(6 + m, 0.0);
            } else if s2_idx <= n_groove_s2 {
                let c_idx = (s2_idx - 1) % conf_bank_for_s2.len();
                let (_, v_lig) = Self::compute_conformer_principal_axes(&conf_bank_for_s2[c_idx]);
                let v_lig_t = transpose3(&v_lig);
                let v_poc = &sub_axes[sub_i];
                let v1 = [v_poc[0][0], v_poc[1][0], v_poc[2][0]];
                let v2 = [v_poc[0][1], v_poc[1][1], v_poc[2][1]];
                let (s1, s2_sign) = sign_pairs[((s2_idx - 1) / cluster_centers.len().max(1)) % 4];
                let t1 = scale3(v1, s1);
                let t2 = scale3(v2, s2_sign);
                let t3 = cross3(t1, t2);
                let v_tgt = [
                    [t1[0], t2[0], t3[0]],
                    [t1[1], t2[1], t3[1]],
                    [t1[2], t2[2], t3[2]],
                ];
                let r_mat = matmul3(&v_tgt, &v_lig_t);
                let omega_seed = so3_log_map(&r_mat);
                q.extend_from_slice(&cl_r);
                q.extend_from_slice(&omega_seed);
                if m > 0 {
                    let th_src = if c_idx < theta_bank_for_metal.len() {
                        &theta_bank_for_metal[c_idx]
                    } else {
                        &torsion_bank[c_idx % torsion_bank.len()]
                    };
                    q.extend_from_slice(th_src);
                }
            } else {
                let sp = &sobol_pos_s2[s2_idx % sobol_pos_s2.len()];
                let jitter = [
                    (sp[0] / PI) * 0.75,
                    (sp[1] / PI) * 0.75,
                    (sp[2] / PI) * 0.75,
                ];
                let r_seed = add3(cl_r, jitter);
                let rot_idx = (s2_idx / cluster_centers.len().max(1)) % 24;
                let axis = fib_axes_24[rot_idx];
                let angle = (((rot_idx as f64 + 1.0) * golden_conj).fract() * 2.0 - 1.0) * PI;
                let omega_seed = scale3(axis, angle);
                q.extend_from_slice(&r_seed);
                q.extend_from_slice(&omega_seed);
                if m > 0 {
                    q.extend_from_slice(&torsion_bank[(n_slice1_target + s2_idx) % torsion_bank.len()]);
                }
            }
            q_list.push(q);
            s2_idx += 1;
        }

        // Slice 3 (25%): Expanded Exploration Seeds around pocket_center
        let base_r = sub3(pocket_center, lig_centroid);
        let cavity_r = sub3(cavity_centroid, lig_centroid);
        let mut rng = DeterministicRng::new(2026);
        let n_slice3_actual = num_seeds.saturating_sub(q_list.len()).max(1);
        let fib_axes_s3 = fibonacci_sphere_rays(n_slice3_actual);

        let mut s3_idx = 0_usize;
        while q_list.len() < num_seeds {
            let mut q = Vec::with_capacity(6 + m);
            if s3_idx == 0 {
                q.extend_from_slice(&base_r);
                q.extend_from_slice(&[0.0, 0.0, 0.0]);
                q.resize(6 + m, 0.0);
            } else {
                let sub_r = sub3(cluster_centers[s3_idx % cluster_centers.len()], lig_centroid);
                let target_r = if s3_idx % 2 == 0 { sub_r } else { cavity_r };
                let alpha_bridge = (((s3_idx % 4) as f64) / 4.0) * 0.55;
                let anchor_r = add3(
                    scale3(base_r, 1.0 - alpha_bridge),
                    scale3(target_r, alpha_bridge),
                );
                let r_jit = add3(anchor_r, scale3(rng.randn3(), 1.15));
                let axis = fib_axes_s3[s3_idx % n_slice3_actual];
                let angle = (rng.next_f64() * 2.0 - 1.0) * PI;
                let omega_jit = scale3(axis, angle);
                q.extend_from_slice(&r_jit);
                q.extend_from_slice(&omega_jit);
                if m > 0 {
                    q.extend_from_slice(&torsion_bank[(n_after_slice2 + s3_idx) % torsion_bank.len()]);
                }
            }
            q_list.push(q);
            s3_idx += 1;
        }

        let max_metal_seeds = (num_seeds / 4).max(8).min(num_seeds / 2);
        if max_metal_seeds > 0 {
            let metal_seeds = self.generate_metal_chelation_seeds(
                receptor,
                ligand,
                pocket_center,
                pocket_radius,
                &conf_bank_for_metal,
                &theta_bank_for_metal,
                max_metal_seeds,
            );
            if !metal_seeds.is_empty() {
                let n_m = metal_seeds.len().min(num_seeds);
                q_list.truncate(num_seeds - n_m);
                q_list.extend(metal_seeds.into_iter().take(n_m));
            }
        }

        q_list.truncate(num_seeds);
        q_list
    }

    pub fn compute_hotspot_principal_axes(
        &self,
        hotspots: &[PocketHotspot],
        fallback_center: [f64; 3],
    ) -> ([f64; 3], [f64; 3], [[f64; 3]; 3]) {
        if hotspots.len() < 3 {
            let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            return (fallback_center, [4.0, 2.0, 1.0], eye);
        }
        let mut w_sum = 0.0_f64;
        let mut hs_mean = [0.0_f64; 3];
        for h in hotspots {
            let w = h.favorable_score.max(1e-4);
            w_sum += w;
            hs_mean = add3(hs_mean, scale3(h.coord, w));
        }
        hs_mean = scale3(hs_mean, 1.0 / w_sum);

        let mut cov = [[0.0_f64; 3]; 3];
        for h in hotspots {
            let w = h.favorable_score.max(1e-4) / w_sum;
            let d = sub3(h.coord, hs_mean);
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += w * d[i] * d[j];
                }
            }
        }
        for i in 0..3 {
            cov[i][i] += 1e-8;
        }
        let (evals, v_hs) = eigen_sym_3x3(&cov);
        (hs_mean, evals, v_hs)
    }

    pub fn compute_void_principal_axes(
        &self,
        receptor: &MoleculeTopology,
        pocket_center: [f64; 3],
        inner_radius: f64,
    ) -> Option<[[f64; 3]; 3]> {
        let n_rec = receptor.num_atoms();
        if n_rec == 0 {
            return None;
        }
        let mut void_pts = Vec::new();
        for ix in -6..=6 {
            let dx = ix as f64;
            for iy in -6..=6 {
                let dy = iy as f64;
                for iz in -6..=6 {
                    let dz = iz as f64;
                    if dx * dx + dy * dy + dz * dz <= inner_radius * inner_radius {
                        let pt = [
                            pocket_center[0] + dx,
                            pocket_center[1] + dy,
                            pocket_center[2] + dz,
                        ];
                        let min_d = receptor
                            .coords_ref
                            .iter()
                            .map(|&rc| norm3(sub3(pt, rc)))
                            .fold(f64::INFINITY, f64::min);
                        if (2.7..=4.8).contains(&min_d) {
                            void_pts.push(pt);
                        }
                    }
                }
            }
        }
        if void_pts.len() < 4 {
            return None;
        }
        let inv_n = 1.0 / (void_pts.len() as f64);
        let mut mean_v = [0.0_f64; 3];
        for &p in &void_pts {
            mean_v = add3(mean_v, p);
        }
        mean_v = scale3(mean_v, inv_n);

        let mut cov = [[0.0_f64; 3]; 3];
        for &p in &void_pts {
            let d = sub3(p, mean_v);
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += d[i] * d[j] * inv_n;
                }
            }
        }
        for i in 0..3 {
            cov[i][i] += 1e-8;
        }
        let (_, v_void) = eigen_sym_3x3(&cov);
        Some(v_void)
    }

    pub fn compute_conformer_principal_axes(
        coords_centered: &[[f64; 3]],
    ) -> ([f64; 3], [[f64; 3]; 3]) {
        let n = coords_centered.len().max(1) as f64;
        let inv_n = 1.0 / n;
        let mut mean_c = [0.0_f64; 3];
        for &p in coords_centered {
            mean_c = add3(mean_c, p);
        }
        mean_c = scale3(mean_c, inv_n);

        let mut cov = [[0.0_f64; 3]; 3];
        for &p in coords_centered {
            let d = sub3(p, mean_c);
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += d[i] * d[j] * inv_n;
                }
            }
        }
        for i in 0..3 {
            cov[i][i] += 1e-8;
        }
        eigen_sym_3x3(&cov)
    }

    pub fn generate_principal_axis_groove_seeds(
        &mut self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        num_seeds: usize,
        pocket_radius: f64,
        reuse_cached_hotspots: bool,
    ) -> Vec<Vec<f64>> {
        let hotspots =
            if reuse_cached_hotspots && self.cavity_centroid.is_some() && !self.last_hotspots.is_empty()
            {
                self.last_hotspots.clone()
            } else {
                self.extract_pocket_hotspots(receptor, pocket_center, pocket_radius, 1.5)
            };

        let (hs_mean, evals_hs, v_hs) =
            self.compute_hotspot_principal_axes(&hotspots, pocket_center);
        let v_void = self.compute_void_principal_axes(receptor, pocket_center, 6.2);

        let n_lig = ligand.num_atoms();
        let inv_n = 1.0 / (n_lig.max(1) as f64);
        let mut lig_centroid = [0.0_f64; 3];
        for &p in &ligand.coords_ref {
            lig_centroid = add3(lig_centroid, p);
        }
        lig_centroid = scale3(lig_centroid, inv_n);
        let ref_rg = (ligand
            .coords_ref
            .iter()
            .map(|&p| {
                let d = sub3(p, lig_centroid);
                dot3(d, d)
            })
            .sum::<f64>()
            * inv_n
            + 1e-6)
            .sqrt();
        let hs_rg = (evals_hs[0] + evals_hs[1] + evals_hs[2]).max(1e-6).sqrt();
        let target_rg = (0.75 * hs_rg + 0.25 * ref_rg).clamp(0.70 * ref_rg, 1.55 * ref_rg);

        let (mut th_all, mut confs_all) =
            generate_strain_free_torsion_ensemble(ligand, 32, None, 2026);
        let (mut th_b, mut conf_b) =
            generate_strain_free_torsion_ensemble(ligand, 32, Some(target_rg), 2027);
        th_all.append(&mut th_b);
        confs_all.append(&mut conf_b);

        let shifts = [-1.5_f64, 0.0, 1.5];
        let mut hs_centers = if norm3(sub3(hs_mean, pocket_center)) <= 4.5 {
            vec![pocket_center, scale3(add3(pocket_center, hs_mean), 0.5)]
        } else {
            vec![pocket_center]
        };
        for &sc in self.subpocket_centers.iter().take(3) {
            if norm3(sub3(sc, pocket_center)) <= 5.5
                && hs_centers.iter().all(|&c| norm3(sub3(sc, c)) >= 1.5)
            {
                hs_centers.push(sc);
            }
        }

        let build_groove_pool = |v_poc: &[[f64; 3]; 3], centers_use: &[[f64; 3]]| -> Vec<Vec<f64>> {
            let v1 = [v_poc[0][0], v_poc[1][0], v_poc[2][0]];
            let v2 = [v_poc[0][1], v_poc[1][1], v_poc[2][1]];
            let v3 = [v_poc[0][2], v_poc[1][2], v_poc[2][2]];
            let mut pool = Vec::new();

            for c_idx in 0..confs_all.len() {
                let (_, v_lig) = Self::compute_conformer_principal_axes(&confs_all[c_idx]);
                let v_lig_t = transpose3(&v_lig);
                for &s1 in &[1.0_f64, -1.0] {
                    let t1 = scale3(v1, s1);
                    let t2_cands = [v2, scale3(v2, -1.0), v3, scale3(v3, -1.0)];
                    for &t2 in &t2_cands {
                        let t3 = cross3(t1, t2);
                        let v_tgt = [
                            [t1[0], t2[0], t3[0]],
                            [t1[1], t2[1], t3[1]],
                            [t1[2], t2[2], t3[2]],
                        ];
                        let r_mat = matmul3(&v_tgt, &v_lig_t);
                        let omega = so3_log_map(&r_mat);
                        for &b_c in centers_use {
                            for &sh in &shifts {
                                let pos = add3(b_c, scale3(v1, sh));
                                let r_vec = sub3(pos, lig_centroid);
                                let mut q = Vec::with_capacity(6 + th_all[c_idx].len());
                                q.extend_from_slice(&r_vec);
                                q.extend_from_slice(&omega);
                                q.extend_from_slice(&th_all[c_idx]);
                                pool.push(q);
                            }
                        }
                    }
                }
            }
            pool
        };

        let manifold = TorsionManifold::new(ligand, false);
        let n_rec = receptor.num_atoms();

        let pick_diverse = |q_pool: Vec<Vec<f64>>, k_pick: usize| -> Vec<Vec<f64>> {
            if k_pick == 0 || q_pool.is_empty() {
                return Vec::new();
            }
            let scored_poses: Vec<(f64, Vec<[f64; 3]>)> = q_pool
                .par_iter()
                .map(|q| {
                    let pose = manifold.forward(q);
                    let mut gauss = 0.0_f64;
                    let mut hb = 0.0_f64;
                    let mut lipo = 0.0_f64;
                    let mut rep = 0.0_f64;

                    for i in 0..n_lig {
                        let rl = ligand.vdw_radii[i];
                        let ld = ligand.is_donor[i];
                        let la = ligand.is_acceptor[i];
                        let ll = ligand.is_hydrophobic[i];

                        for a in 0..n_rec {
                            let d = norm3(sub3(pose[i], receptor.coords_ref[a]));
                            let ds = d - (rl + receptor.vdw_radii[a]);
                            if ds < -0.35 {
                                let p1 = -(ds + 0.35);
                                rep += 0.35 * p1 * p1;
                            }
                            if ds < -0.65 {
                                let p2 = -0.65 - ds;
                                rep += 8.0 * p2 * p2;
                            }
                            if d < 8.0 {
                                let g_arg = ds / 0.85;
                                gauss += -0.055 * (-g_arg * g_arg).reference_exp();
                                if (ld && receptor.is_acceptor[a]) || (la && receptor.is_donor[a]) {
                                    let h_arg = (ds + 0.35) / 0.55;
                                    hb += -0.85 * (-h_arg * h_arg).reference_exp();
                                }
                                if ll && receptor.is_hydrophobic[a] {
                                    let l_arg = ds.max(0.0) / 1.25;
                                    lipo += -0.045 * (-l_arg * l_arg).reference_exp();
                                }
                            }
                        }
                    }
                    (gauss + hb + lipo + rep, pose)
                })
                .collect();

            let mut order: Vec<usize> = (0..q_pool.len()).collect();
            order.sort_by(|&a, &b| {
                scored_poses[a]
                    .0
                    .partial_cmp(&scored_poses[b].0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut picked: Vec<usize> = Vec::with_capacity(k_pick);
            for &idx in &order {
                let p_cand = &scored_poses[idx].1;
                let distinct = picked.iter().all(|&k| {
                    let p_ref = &scored_poses[k].1;
                    let sum_sq: f64 = p_cand
                        .iter()
                        .zip(p_ref.iter())
                        .map(|(&a, &b)| {
                            let d = sub3(a, b);
                            dot3(d, d)
                        })
                        .sum();
                    (sum_sq * inv_n).sqrt() >= 1.75
                });
                if distinct {
                    picked.push(idx);
                    if picked.len() >= k_pick {
                        break;
                    }
                }
            }
            if picked.len() < k_pick {
                for &idx in &order {
                    if !picked.contains(&idx) {
                        picked.push(idx);
                        if picked.len() >= k_pick {
                            break;
                        }
                    }
                }
            }
            picked
                .into_iter()
                .take(k_pick)
                .map(|i| q_pool[i].clone())
                .collect()
        };

        if let Some(ref vv) = v_void {
            let k_hs = ((0.60 * (num_seeds as f64)).round() as usize).min(num_seeds);
            let k_vd = num_seeds.saturating_sub(k_hs);
            let mut q_hs = pick_diverse(build_groove_pool(&v_hs, &hs_centers), k_hs);
            let mut q_vd = pick_diverse(build_groove_pool(vv, &[pocket_center]), k_vd);
            q_hs.append(&mut q_vd);
            q_hs.truncate(num_seeds);
            return q_hs;
        }

        pick_diverse(build_groove_pool(&v_hs, &hs_centers), num_seeds)
    }
}
