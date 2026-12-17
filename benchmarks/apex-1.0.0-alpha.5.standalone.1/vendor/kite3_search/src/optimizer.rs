//! Multi-Core Parallel Manifold Optimization Engine: Batched BPMC + Grid ADADELTA +
//! Pairwise ADADELTA Bridge + Armijo-Backtracking L-BFGS + Soft-to-Hard Repulsion Annealing.

use apex_math::ReferenceMath;
use crate::manifold::{add3, dot3, norm3, scale3, sub3, TorsionManifold};
use crate::scoring::{KITE3ScoringFunction, ScoringWeights, TrilinearGrid};
use crate::seeder::{fibonacci_sphere_rays, wrap_angle, DeterministicRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};

static GRID_EVAL_COUNT: AtomicU64 = AtomicU64::new(0);
static GRID_GRAD_EVAL_COUNT: AtomicU64 = AtomicU64::new(0);
static EXACT_EVAL_COUNT: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn reset_eval_counters() {
    GRID_EVAL_COUNT.store(0, Ordering::Relaxed);
    GRID_GRAD_EVAL_COUNT.store(0, Ordering::Relaxed);
    EXACT_EVAL_COUNT.store(0, Ordering::Relaxed);
}

#[inline]
pub fn record_grid_eval(need_grad: bool) {
    GRID_EVAL_COUNT.fetch_add(1, Ordering::Relaxed);
    if need_grad {
        GRID_GRAD_EVAL_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn record_exact_eval() {
    EXACT_EVAL_COUNT.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn get_eval_counters() -> (u64, u64, u64) {
    (
        GRID_EVAL_COUNT.load(Ordering::Relaxed),
        GRID_GRAD_EVAL_COUNT.load(Ordering::Relaxed),
        EXACT_EVAL_COUNT.load(Ordering::Relaxed),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizerConfig {
    pub num_walkers: usize,
    pub adadelta_steps: usize,
    pub adadelta_rho: f64,
    pub adadelta_eps: f64,
    pub step_scale_tr: f64,
    pub step_scale_rot: f64,
    pub step_scale_tor: f64,
    pub bpmc_cycles: usize,
    pub kt_temperature: f64,
    pub pairwise_top_k: usize,
    pub pairwise_adadelta_steps: usize,
    pub lbfgs_top_k: usize,
    pub lbfgs_steps: usize,
    pub rmsd_cluster_cutoff: f64,
    pub enable_soft_to_hard_annealing: bool,
    pub soft_phase_repulsion: f64,
    pub soft_phase_vdw_allowance: f64,
    pub soft_phase_confinement: f64,
    pub lbfgs_soft_steps: usize,
    pub lbfgs_hard_steps: usize,
    pub enable_lever_arm_scaling: bool,
    pub lever_arm_pivot_threshold: usize,
    pub lever_arm_scale_denom: f64,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            num_walkers: 192,
            adadelta_steps: 50,
            adadelta_rho: 0.90,
            adadelta_eps: 1e-5,
            step_scale_tr: 0.35,
            step_scale_rot: 0.25,
            step_scale_tor: 0.45,
            bpmc_cycles: 3,
            kt_temperature: 1.20,
            pairwise_top_k: 32,
            pairwise_adadelta_steps: 18,
            lbfgs_top_k: 16,
            lbfgs_steps: 30,
            rmsd_cluster_cutoff: 1.5,
            enable_soft_to_hard_annealing: false,
            soft_phase_repulsion: 0.38,
            soft_phase_vdw_allowance: 0.14,
            soft_phase_confinement: 0.35,
            lbfgs_soft_steps: 18,
            lbfgs_hard_steps: 16,
            enable_lever_arm_scaling: false,
            lever_arm_pivot_threshold: 4,
            lever_arm_scale_denom: 6.0,
        }
    }
}

/// Greedy RMSD-based diversity selector returning up to `top_k` distinct basin indices.
pub fn select_diverse_top_indices(
    coords_list: &[Vec<[f64; 3]>],
    scores: &[f64],
    top_k: usize,
    rmsd_thresh: f64,
) -> Vec<usize> {
    let n = coords_list.len().min(scores.len());
    let target_k = top_k.min(n);
    if target_k == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut selected: Vec<usize> = Vec::with_capacity(target_k);
    for &idx in &order {
        let cand = &coords_list[idx];
        let inv_atoms = 1.0 / (cand.len().max(1) as f64);
        let is_distinct = selected.iter().all(|&kept| {
            let ref_c = &coords_list[kept];
            let sum_sq: f64 = cand
                .iter()
                .zip(ref_c.iter())
                .map(|(&a, &b)| {
                    let d = sub3(a, b);
                    dot3(d, d)
                })
                .sum();
            (sum_sq * inv_atoms).sqrt() >= rmsd_thresh
        });
        if is_distinct {
            selected.push(idx);
            if selected.len() >= target_k {
                return selected;
            }
        }
    }

    let half_thresh = 0.5 * rmsd_thresh;
    if half_thresh > 1e-4 {
        for &idx in &order {
            if selected.contains(&idx) {
                continue;
            }
            let cand = &coords_list[idx];
            let inv_atoms = 1.0 / (cand.len().max(1) as f64);
            let is_distinct = selected.iter().all(|&kept| {
                let ref_c = &coords_list[kept];
                let sum_sq: f64 = cand
                    .iter()
                    .zip(ref_c.iter())
                    .map(|(&a, &b)| {
                        let d = sub3(a, b);
                        dot3(d, d)
                    })
                    .sum();
                (sum_sq * inv_atoms).sqrt() >= half_thresh
            });
            if is_distinct {
                selected.push(idx);
                if selected.len() >= target_k {
                    return selected;
                }
            }
        }
    }

    for &idx in &order {
        if !selected.contains(&idx) {
            selected.push(idx);
            if selected.len() >= target_k {
                break;
            }
        }
    }
    selected
}

/// Greedy non-maximum suppression (NMS) clustering of docked poses by heavy-atom RMSD.
pub fn nms_pose_clustering(
    coords_batch: &[Vec<[f64; 3]>],
    energies: &[f64],
    q_batch: &[Vec<f64>],
    rmsd_cutoff: f64,
    max_poses: usize,
) -> (Vec<Vec<[f64; 3]>>, Vec<f64>, Vec<Vec<f64>>) {
    let (p, e, q, _) =
        nms_pose_clustering_with_indices(coords_batch, energies, q_batch, rmsd_cutoff, max_poses);
    (p, e, q)
}

/// Greedy non-maximum suppression (NMS) clustering returning the surviving input indices alongside poses.
pub fn nms_pose_clustering_with_indices(
    coords_batch: &[Vec<[f64; 3]>],
    energies: &[f64],
    q_batch: &[Vec<f64>],
    rmsd_cutoff: f64,
    max_poses: usize,
) -> (Vec<Vec<[f64; 3]>>, Vec<f64>, Vec<Vec<f64>>, Vec<usize>) {
    let mut order: Vec<usize> = (0..energies.len()).collect();
    order.sort_by(|&a, &b| {
        energies[a]
            .partial_cmp(&energies[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut keep_indices: Vec<usize> = Vec::new();
    for idx in order {
        let cand = &coords_batch[idx];
        let mut is_distinct = true;
        let inv_n = 1.0 / (cand.len().max(1) as f64);
        for &kept in &keep_indices {
            let ref_c = &coords_batch[kept];
            let sum_sq: f64 = cand
                .iter()
                .zip(ref_c.iter())
                .map(|(&a, &b)| {
                    let d = sub3(a, b);
                    dot3(d, d)
                })
                .sum();
            if (sum_sq * inv_n).sqrt() < rmsd_cutoff {
                is_distinct = false;
                break;
            }
        }
        if is_distinct {
            keep_indices.push(idx);
            if keep_indices.len() >= max_poses {
                break;
            }
        }
    }

    (
        keep_indices.iter().map(|&i| coords_batch[i].clone()).collect(),
        keep_indices.iter().map(|&i| energies[i]).collect(),
        keep_indices.iter().map(|&i| q_batch[i].clone()).collect(),
        keep_indices,
    )
}

pub struct ManifoldDockingOptimizer<'a> {
    pub manifold: &'a TorsionManifold,
    pub scoring_fn: &'a KITE3ScoringFunction,
    pub config: OptimizerConfig,
    pub fast_grid: Option<&'a TrilinearGrid>,
    pub pocket_center: Option<[f64; 3]>,
    pub subpocket_centers: Vec<[f64; 3]>,
    pub conformer_thetas: Vec<Vec<f64>>,
}

impl<'a> ManifoldDockingOptimizer<'a> {
    pub fn new(
        manifold: &'a TorsionManifold,
        scoring_fn: &'a KITE3ScoringFunction,
        config: OptimizerConfig,
        fast_grid: Option<&'a TrilinearGrid>,
        pocket_center: Option<[f64; 3]>,
    ) -> Self {
        Self {
            manifold,
            scoring_fn,
            config,
            fast_grid,
            pocket_center,
            subpocket_centers: Vec::new(),
            conformer_thetas: Vec::new(),
        }
    }

    pub fn with_basin_hopping_targets(
        mut self,
        subpocket_centers: Vec<[f64; 3]>,
        conformer_thetas: Vec<Vec<f64>>,
    ) -> Self {
        self.subpocket_centers = subpocket_centers;
        self.conformer_thetas = conformer_thetas;
        self
    }

    pub fn build_soft_phase_weights(&self) -> ScoringWeights {
        let mut w = self.scoring_fn.weights.clone();
        w.w_repulsion = self.config.soft_phase_repulsion;
        w.vdw_soft_allowance = self.config.soft_phase_vdw_allowance;
        w.pocket_center_confinement = self.config.soft_phase_confinement;
        w.w_hbond = w.w_hbond.min(-0.95);
        w.w_hydrophobic = w.w_hydrophobic.min(-0.048);
        w
    }

    pub fn build_hard_phase_weights(&self) -> ScoringWeights {
        let mut w = self.scoring_fn.weights.clone();
        w.w_repulsion = 0.72;
        w.vdw_soft_allowance = 0.04;
        w.pocket_center_confinement = 0.25;
        w.w_hbond = w.w_hbond.min(-0.85);
        w.w_hydrophobic = w.w_hydrophobic.min(-0.042);
        w
    }

    #[inline]
    pub fn evaluate_state_with_grad(
        &self,
        q: &[f64],
        use_fast_grid: bool,
        weights_override: Option<&ScoringWeights>,
        need_grad: bool,
    ) -> (Vec<[f64; 3]>, f64, Vec<f64>) {
        let lig_coords = self.manifold.forward(q);
        if use_fast_grid && weights_override.is_none() {
            if let Some(grid) = self.fast_grid {
                let (e, atom_grads) = self
                    .scoring_fn
                    .evaluate_grid_fast_with_grad(&lig_coords, grid, need_grad);
                let grad_q = if need_grad {
                    self.manifold.backward_from_atom_grads(q, &atom_grads)
                } else {
                    Vec::new()
                };
                return (lig_coords, e, grad_q);
            }
        }

        let (bd, atom_grads) = self.scoring_fn.evaluate_detailed_with_grad(
            &lig_coords,
            weights_override,
            self.pocket_center,
            need_grad,
        );
        let grad_q = if need_grad {
            self.manifold.backward_from_atom_grads(q, &atom_grads)
        } else {
            Vec::new()
        };
        (lig_coords, bd.total, grad_q)
    }

    /// Budget-equalized short-memory manifold L-BFGS (`m = 5`) on the unchanged fast trilinear grid
    /// with bounded Armijo backtracking line search and hard per-walker evaluation cap `max_grid_evals`.
    pub fn run_lbfgs_grid_budgeted(
        &self,
        q_start: &[f64],
        max_grid_evals: usize,
    ) -> (Vec<f64>, f64, usize, usize) {
        let d = self.manifold.dim();
        let m = 5usize;
        let mut q = q_start.to_vec();
        for j in 6..d {
            q[j] = wrap_angle(q[j]);
        }
        if max_grid_evals == 0 {
            return (q, 0.0, 0, 0);
        }

        let (_, mut f_val, mut grad) = self.evaluate_state_with_grad(&q, true, None, true);
        let mut evals_used = 1usize;
        let mut grad_evals_used = 1usize;

        let mut best_q = q.clone();
        let mut best_f = f_val;

        let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m);
        let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m);
        let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(m);

        while evals_used < max_grid_evals {
            let g_norm: f64 = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
            if g_norm < 1e-4 || !g_norm.is_finite() {
                break;
            }

            let mut q_dir = grad.clone();
            let k_hist = s_hist.len();
            let mut alphas = vec![0.0_f64; k_hist];
            for i in (0..k_hist).rev() {
                let s_i = &s_hist[i];
                let y_i = &y_hist[i];
                let a_i = rho_hist[i]
                    * s_i
                        .iter()
                        .zip(q_dir.iter())
                        .map(|(&s, &qd)| s * qd)
                        .sum::<f64>();
                alphas[i] = a_i;
                for j in 0..d {
                    q_dir[j] -= a_i * y_i[j];
                }
            }

            let gamma = if k_hist > 0 {
                let s_last = &s_hist[k_hist - 1];
                let y_last = &y_hist[k_hist - 1];
                let sy: f64 = s_last.iter().zip(y_last.iter()).map(|(&s, &y)| s * y).sum();
                let yy: f64 = y_last.iter().map(|&y| y * y).sum();
                if yy > 1e-12 && sy > 1e-12 {
                    (sy / yy).clamp(1e-3, 1.0)
                } else {
                    0.15
                }
            } else {
                (0.25 / g_norm.max(1.0)).clamp(1e-3, 0.25)
            };

            let mut r_dir: Vec<f64> = q_dir.iter().map(|&qd| gamma * qd).collect();
            for i in 0..k_hist {
                let s_i = &s_hist[i];
                let y_i = &y_hist[i];
                let b_i = rho_hist[i]
                    * y_i
                        .iter()
                        .zip(r_dir.iter())
                        .map(|(&y, &rd)| y * rd)
                        .sum::<f64>();
                let diff = alphas[i] - b_i;
                for j in 0..d {
                    r_dir[j] += s_i[j] * diff;
                }
            }

            let mut dir: Vec<f64> = r_dir.iter().map(|&r| -r).collect();
            let mut dg: f64 = dir.iter().zip(grad.iter()).map(|(&p_j, &g_j)| p_j * g_j).sum();
            if dg >= -1e-12 || !dg.is_finite() {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                let fallback_scale = (0.25 / g_norm.max(1.0)).clamp(1e-3, 0.25);
                dir = grad.iter().map(|&g| -fallback_scale * g).collect();
                dg = dir.iter().zip(grad.iter()).map(|(&p_j, &g_j)| p_j * g_j).sum();
            }

            let dir_norm: f64 = dir.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if dir_norm > 1.25 {
                let sc = 1.25 / dir_norm;
                for x in &mut dir {
                    *x *= sc;
                }
                dg *= sc;
            }

            let mut step_alpha = 1.0_f64;
            let c1 = 1e-4_f64;
            let mut accepted: Option<(Vec<f64>, f64, Vec<f64>)> = None;
            for _ls in 0..4 {
                if evals_used >= max_grid_evals {
                    break;
                }
                let mut q_try = vec![0.0_f64; d];
                for j in 0..d {
                    q_try[j] = q[j] + step_alpha * dir[j];
                }
                for j in 6..d {
                    q_try[j] = wrap_angle(q_try[j]);
                }

                let (_, f_try, g_try) = self.evaluate_state_with_grad(&q_try, true, None, true);
                evals_used += 1;
                grad_evals_used += 1;

                if f_try.is_finite() && f_try < best_f {
                    best_f = f_try;
                    best_q.clone_from(&q_try);
                }
                if f_try.is_finite() && f_try <= f_val + c1 * step_alpha * dg {
                    accepted = Some((q_try, f_try, g_try));
                    break;
                }
                step_alpha *= 0.35;
            }

            if let Some((q_next, f_next, g_next)) = accepted {
                let mut s_vec = vec![0.0_f64; d];
                let mut y_vec = vec![0.0_f64; d];
                for j in 0..d {
                    s_vec[j] = if j >= 6 {
                        wrap_angle(q_next[j] - q[j])
                    } else {
                        q_next[j] - q[j]
                    };
                    y_vec[j] = g_next[j] - grad[j];
                }
                let sy: f64 = s_vec.iter().zip(y_vec.iter()).map(|(&s, &y)| s * y).sum();
                if sy > 1e-10 && sy.is_finite() {
                    if s_hist.len() == m {
                        s_hist.pop_front();
                        y_hist.pop_front();
                        rho_hist.pop_front();
                    }
                    s_hist.push_back(s_vec);
                    y_hist.push_back(y_vec);
                    rho_hist.push_back(1.0 / sy);
                }
                q = q_next;
                f_val = f_next;
                grad = g_next;
            } else {
                break;
            }
        }

        (best_q, best_f, evals_used, grad_evals_used)
    }

    /// Parallel local minimization across all walkers in `q_init`.
    /// When `use_grid == true`, runs budget-equalized short-memory manifold L-BFGS (`max_grid_evals = num_steps + 2`).
    /// When `use_grid == false`, runs the exact unchanged ADADELTA loop.
    pub fn batched_adadelta_relax(
        &self,
        q_init: &[Vec<f64>],
        num_steps: usize,
        use_fast_grid: bool,
        weights_override: Option<&ScoringWeights>,
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let cfg = &self.config;
        let d = self.manifold.dim();
        let use_grid = use_fast_grid && weights_override.is_none() && self.fast_grid.is_some();

        if use_grid {
            let max_grid_evals = num_steps + 2;
            let results: Vec<(Vec<f64>, f64)> = q_init
                .par_iter()
                .map(|q0| {
                    let (best_q, best_f, _, _) = self.run_lbfgs_grid_budgeted(q0, max_grid_evals);
                    (best_q, best_f)
                })
                .collect();
            let mut best_qs = Vec::with_capacity(results.len());
            let mut best_es = Vec::with_capacity(results.len());
            for (q, e) in results {
                best_qs.push(q);
                best_es.push(e);
            }
            return (best_qs, best_es);
        }

        let mut scale_vec = vec![1.0_f64; d];
        scale_vec[0] = cfg.step_scale_tr;
        scale_vec[1] = cfg.step_scale_tr;
        scale_vec[2] = cfg.step_scale_tr;
        scale_vec[3] = cfg.step_scale_rot;
        scale_vec[4] = cfg.step_scale_rot;
        scale_vec[5] = cfg.step_scale_rot;

        if d > 6 {
            if cfg.enable_lever_arm_scaling {
                let lever = self.manifold.compute_kinematic_lever_arm_scales(
                    cfg.lever_arm_pivot_threshold,
                    cfg.lever_arm_scale_denom,
                );
                for k in 0..(d - 6) {
                    scale_vec[6 + k] = cfg.step_scale_tor * lever[k];
                }
            } else {
                for k in 0..(d - 6) {
                    scale_vec[6 + k] = cfg.step_scale_tor;
                }
            }
        }
        if !use_grid && self.fast_grid.is_some() {
            for s in &mut scale_vec {
                *s *= 0.65;
            }
        }

        let results: Vec<(Vec<f64>, f64)> = q_init
            .par_iter()
            .map(|q0| {
                let mut q = q0.clone();
                let mut acc_grad_sq = vec![0.0_f64; d];
                let mut acc_delta_sq = vec![0.0_f64; d];

                let (_, mut best_e, _) =
                    self.evaluate_state_with_grad(&q, use_grid, weights_override, false);
                let mut best_q = q.clone();

                for _ in 0..num_steps {
                    let (_, e, mut grad) =
                        self.evaluate_state_with_grad(&q, use_grid, weights_override, true);
                    if e < best_e {
                        best_e = e;
                        best_q.clone_from(&q);
                    }

                    let g_norm: f64 = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
                    if g_norm > 50.0 {
                        let clip = 50.0 / g_norm;
                        for g in &mut grad {
                            *g *= clip;
                        }
                    }

                    for j in 0..d {
                        acc_grad_sq[j] = cfg.adadelta_rho * acc_grad_sq[j]
                            + (1.0 - cfg.adadelta_rho) * grad[j] * grad[j];
                        let rms_delta = (acc_delta_sq[j] + cfg.adadelta_eps).sqrt();
                        let rms_grad = (acc_grad_sq[j] + cfg.adadelta_eps).sqrt();
                        let delta_q = -scale_vec[j] * (rms_delta / rms_grad) * grad[j];
                        acc_delta_sq[j] = cfg.adadelta_rho * acc_delta_sq[j]
                            + (1.0 - cfg.adadelta_rho) * delta_q * delta_q;
                        q[j] += delta_q;
                    }
                    for j in 6..d {
                        q[j] = wrap_angle(q[j]);
                    }
                }

                let (_, final_e, _) =
                    self.evaluate_state_with_grad(&q, use_grid, weights_override, false);
                if final_e < best_e {
                    best_e = final_e;
                    best_q = q;
                }
                (best_q, best_e)
            })
            .collect();

        let mut best_qs = Vec::with_capacity(results.len());
        let mut best_es = Vec::with_capacity(results.len());
        for (q, e) in results {
            best_qs.push(q);
            best_es.push(e);
        }
        (best_qs, best_es)
    }

    fn pairwise_adadelta_refine_top_k(
        &self,
        q_candidates: &[Vec<f64>],
        e_grid_candidates: &[f64],
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let cfg = &self.config;
        let b = q_candidates.len();
        let k_pair = cfg.pairwise_top_k.min(b);

        let mut q_updated = q_candidates.to_vec();
        let eval_init: Vec<(Vec<[f64; 3]>, f64)> = q_updated
            .par_iter()
            .map(|q| {
                let (c, e, _) = self.evaluate_state_with_grad(q, false, None, false);
                (c, e)
            })
            .collect();
        let coords_all: Vec<Vec<[f64; 3]>> = eval_init.iter().map(|x| x.0.clone()).collect();
        let mut e_exact_all: Vec<f64> = eval_init.iter().map(|x| x.1).collect();

        if k_pair == 0 || cfg.pairwise_adadelta_steps == 0 {
            return (q_updated, e_exact_all);
        }

        let rmsd_pair_thresh = 1.15_f64;
        let is_distinct_from = |idx: usize, chosen: &[usize], thresh: f64| -> bool {
            let cand = &coords_all[idx];
            let inv_n = 1.0 / (cand.len().max(1) as f64);
            chosen.iter().all(|&k| {
                let ref_c = &coords_all[k];
                let sum_sq: f64 = cand
                    .iter()
                    .zip(ref_c.iter())
                    .map(|(&a, &b)| {
                        let d = sub3(a, b);
                        dot3(d, d)
                    })
                    .sum();
                (sum_sq * inv_n).sqrt() >= thresh
            })
        };

        if cfg.enable_soft_to_hard_annealing {
            let soft_w = self.build_soft_phase_weights();
            let e_soft_all: Vec<f64> = q_updated
                .par_iter()
                .map(|q| self.evaluate_state_with_grad(q, false, Some(&soft_w), false).1)
                .collect();

            let div_grid = select_diverse_top_indices(&coords_all, e_grid_candidates, k_pair, rmsd_pair_thresh);
            let div_soft = select_diverse_top_indices(&coords_all, &e_soft_all, k_pair, rmsd_pair_thresh);
            let div_exact = select_diverse_top_indices(&coords_all, &e_exact_all, k_pair, rmsd_pair_thresh);

            let n_grid_pick = (k_pair / 2).max(1);
            let mut chosen: Vec<usize> = div_grid.iter().copied().take(n_grid_pick).collect();
            for &idx in &div_soft {
                if !chosen.contains(&idx) && is_distinct_from(idx, &chosen, rmsd_pair_thresh) {
                    chosen.push(idx);
                    if chosen.len() >= k_pair {
                        break;
                    }
                }
            }
            for &idx in &div_exact {
                if chosen.len() >= k_pair {
                    break;
                }
                if !chosen.contains(&idx) && is_distinct_from(idx, &chosen, rmsd_pair_thresh) {
                    chosen.push(idx);
                }
            }
            for &idx in div_grid.iter().chain(div_soft.iter()).chain(div_exact.iter()) {
                if chosen.len() >= k_pair {
                    break;
                }
                if !chosen.contains(&idx) {
                    chosen.push(idx);
                }
            }
            chosen.truncate(k_pair);

            let q_sub: Vec<Vec<f64>> = chosen.iter().map(|&i| q_updated[i].clone()).collect();
            let (q_sub_rel, e_sub_soft_rel) = self.batched_adadelta_relax(
                &q_sub,
                cfg.pairwise_adadelta_steps,
                false,
                Some(&soft_w),
            );
            let e_sub_exact_after: Vec<f64> = q_sub_rel
                .par_iter()
                .map(|q| self.evaluate_state_with_grad(q, false, None, false).1)
                .collect();

            for (pos, &orig_idx) in chosen.iter().enumerate() {
                if e_sub_soft_rel[pos] < e_soft_all[orig_idx]
                    || e_sub_exact_after[pos] < e_exact_all[orig_idx]
                {
                    q_updated[orig_idx] = q_sub_rel[pos].clone();
                    e_exact_all[orig_idx] = e_sub_exact_after[pos];
                }
            }
            return (q_updated, e_exact_all);
        }

        let div_grid = select_diverse_top_indices(&coords_all, e_grid_candidates, k_pair, rmsd_pair_thresh);
        let div_exact = select_diverse_top_indices(&coords_all, &e_exact_all, k_pair, rmsd_pair_thresh);

        let top_pair_indices: Vec<usize> = if self.scoring_fn.has_metal_site {
            let n_e = (k_pair / 2).max(1);
            let mut chosen: Vec<usize> = div_exact.iter().copied().take(n_e).collect();
            for &idx in &div_grid {
                if !chosen.contains(&idx) && is_distinct_from(idx, &chosen, rmsd_pair_thresh) {
                    chosen.push(idx);
                    if chosen.len() >= k_pair {
                        break;
                    }
                }
            }
            for &idx in div_exact.iter().chain(div_grid.iter()) {
                if chosen.len() >= k_pair {
                    break;
                }
                if !chosen.contains(&idx) {
                    chosen.push(idx);
                }
            }
            chosen.truncate(k_pair);
            chosen
        } else {
            let n_g = ((k_pair * 3) / 5).max(1);
            let mut chosen: Vec<usize> = div_grid.iter().copied().take(n_g).collect();
            for &idx in &div_exact {
                if !chosen.contains(&idx) && is_distinct_from(idx, &chosen, rmsd_pair_thresh) {
                    chosen.push(idx);
                    if chosen.len() >= k_pair {
                        break;
                    }
                }
            }
            for &idx in div_grid.iter().chain(div_exact.iter()) {
                if chosen.len() >= k_pair {
                    break;
                }
                if !chosen.contains(&idx) {
                    chosen.push(idx);
                }
            }
            chosen.truncate(k_pair);
            chosen
        };

        let q_sub: Vec<Vec<f64>> = top_pair_indices
            .iter()
            .map(|&i| q_updated[i].clone())
            .collect();
        let n_pair_steps = if self.scoring_fn.has_metal_site {
            cfg.pairwise_adadelta_steps.max(25)
        } else {
            cfg.pairwise_adadelta_steps
        };

        let (q_sub_rel, e_sub_rel) = self.batched_adadelta_relax(&q_sub, n_pair_steps, false, None);
        for (pos, &orig_idx) in top_pair_indices.iter().enumerate() {
            if e_sub_rel[pos] < e_exact_all[orig_idx] {
                q_updated[orig_idx] = q_sub_rel[pos].clone();
                e_exact_all[orig_idx] = e_sub_rel[pos];
            }
        }

        (q_updated, e_exact_all)
    }

    /// Runs Limited-Memory BFGS (L-BFGS) with Armijo-backtracking line search on a single state.
    fn run_lbfgs_single<F>(&self, q_start: &[f64], max_iter: usize, eval_fn: F) -> (Vec<f64>, f64)
    where
        F: Fn(&[f64], bool) -> (f64, Vec<f64>),
    {
        let d = q_start.len();
        let mut q = q_start.to_vec();
        let (mut f_val, mut grad) = eval_fn(&q, true);
        let mut best_q = q.clone();
        let mut best_f = f_val;

        let history_size = 10_usize;
        let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(history_size);
        let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(history_size);
        let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(history_size);

        for _ in 0..max_iter {
            let g_norm: f64 = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
            if g_norm < 1e-4 || !g_norm.is_finite() {
                break;
            }

            // L-BFGS two-loop recursion
            let mut q_dir = grad.clone();
            let k_len = s_hist.len();
            let mut alphas = vec![0.0_f64; k_len];

            for i in (0..k_len).rev() {
                let s_i = &s_hist[i];
                let y_i = &y_hist[i];
                let rho_i = rho_hist[i];
                let a_i: f64 = rho_i * s_i.iter().zip(q_dir.iter()).map(|(&s, &qd)| s * qd).sum::<f64>();
                alphas[i] = a_i;
                for j in 0..d {
                    q_dir[j] -= a_i * y_i[j];
                }
            }

            let gamma = if let (Some(s_last), Some(y_last)) = (s_hist.back(), y_hist.back()) {
                let sy: f64 = s_last.iter().zip(y_last.iter()).map(|(&s, &y)| s * y).sum();
                let yy: f64 = y_last.iter().map(|&y| y * y).sum();
                if yy > 1e-12 {
                    (sy / yy).clamp(1e-3, 1.0)
                } else {
                    0.25
                }
            } else {
                (1.0 / g_norm.max(1.0)).clamp(1e-2, 0.5)
            };

            let mut r_dir: Vec<f64> = q_dir.iter().map(|&v| v * gamma).collect();
            for i in 0..k_len {
                let s_i = &s_hist[i];
                let y_i = &y_hist[i];
                let rho_i = rho_hist[i];
                let beta: f64 = rho_i * y_i.iter().zip(r_dir.iter()).map(|(&y, &r)| y * r).sum::<f64>();
                let diff = alphas[i] - beta;
                for j in 0..d {
                    r_dir[j] += s_i[j] * diff;
                }
            }

            let mut dir: Vec<f64> = r_dir.into_iter().map(|v| -v).collect();
            let mut dg: f64 = dir.iter().zip(grad.iter()).map(|(&p, &g)| p * g).sum();
            if dg >= 0.0 {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                let inv_g = 0.25 / g_norm.max(1.0);
                dir = grad.iter().map(|&g| -g * inv_g).collect();
                dg = dir.iter().zip(grad.iter()).map(|(&p, &g)| p * g).sum();
            }

            // Cap maximum L-BFGS step length in manifold space
            let dir_norm: f64 = dir.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if dir_norm > 1.25 {
                let sc = 1.25 / dir_norm;
                for v in &mut dir {
                    *v *= sc;
                }
                dg *= sc;
            }

            // Armijo backtracking line search
            let mut accepted_step: Option<(Vec<f64>, f64, Vec<f64>)> = None;
            for &step_alpha in &[1.0, 0.65, 0.35, 0.15, 0.06, 0.02, 0.005] {
                let mut q_try: Vec<f64> = (0..d).map(|j| q[j] + step_alpha * dir[j]).collect();
                for j in 6..d {
                    q_try[j] = wrap_angle(q_try[j]);
                }
                let (f_try, g_try) = eval_fn(&q_try, true);
                if f_try.is_finite() && f_try <= f_val + 1e-4 * step_alpha * dg {
                    accepted_step = Some((q_try, f_try, g_try));
                    break;
                }
            }

            if let Some((q_next, f_next, g_next)) = accepted_step {
                if f_next < best_f {
                    best_f = f_next;
                    best_q.clone_from(&q_next);
                }
                let s_vec: Vec<f64> = (0..d)
                    .map(|j| {
                        if j >= 6 {
                            wrap_angle(q_next[j] - q[j])
                        } else {
                            q_next[j] - q[j]
                        }
                    })
                    .collect();
                let y_vec: Vec<f64> = (0..d).map(|j| g_next[j] - grad[j]).collect();
                let sy: f64 = s_vec.iter().zip(y_vec.iter()).map(|(&s, &y)| s * y).sum();
                if sy > 1e-10 {
                    if s_hist.len() == history_size {
                        s_hist.pop_front();
                        y_hist.pop_front();
                        rho_hist.pop_front();
                    }
                    s_hist.push_back(s_vec);
                    y_hist.push_back(y_vec);
                    rho_hist.push_back(1.0 / sy);
                }
                q = q_next;
                f_val = f_next;
                grad = g_next;
            } else {
                break;
            }
        }

        (best_q, best_f)
    }

    fn lbfgs_refine_top_k(
        &self,
        q_candidates: &[Vec<f64>],
        e_candidates: &[f64],
    ) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<[f64; 3]>>) {
        let cfg = &self.config;
        let top_k = cfg.lbfgs_top_k.min(q_candidates.len());
        let mut q_refined = q_candidates.to_vec();
        let mut e_refined = e_candidates.to_vec();
        if top_k == 0 {
            return (q_refined, e_refined, Vec::new());
        }

        let coords_all: Vec<Vec<[f64; 3]>> = q_candidates
            .par_iter()
            .map(|q| self.manifold.forward(q))
            .collect();
        let rmsd_lbfgs_thresh = 1.10_f64;

        if !cfg.enable_soft_to_hard_annealing {
            let top_indices = select_diverse_top_indices(
                &coords_all,
                e_candidates,
                top_k,
                rmsd_lbfgs_thresh,
            );
            let soft_w = self.build_soft_phase_weights();
            let allow_soft_fallback = self.scoring_fn.ligand.num_atoms() >= 18;

            let polished: Vec<(usize, Vec<f64>, f64)> = top_indices
                .par_iter()
                .map(|&idx| {
                    let (q_done, e_done) =
                        self.run_lbfgs_single(&q_candidates[idx], cfg.lbfgs_steps, |q_in, ng| {
                            let (_, e, g) = self.evaluate_state_with_grad(q_in, false, None, ng);
                            (e, g)
                        });
                    let mut q_best = q_done;
                    let mut e_best = e_done;
                    if allow_soft_fallback && e_best > -5.0 && cfg.lbfgs_steps >= 16 {
                        let (q_soft, _) = self.run_lbfgs_single(&q_candidates[idx], 10, |q_in, ng| {
                            let (_, e, g) =
                                self.evaluate_state_with_grad(q_in, false, Some(&soft_w), ng);
                            (e, g)
                        });
                        let (q_hard, e_hard) =
                            self.run_lbfgs_single(&q_soft, cfg.lbfgs_steps, |q_in, ng| {
                                let (_, e, g) =
                                    self.evaluate_state_with_grad(q_in, false, None, ng);
                                (e, g)
                            });
                        if e_hard.is_finite() && e_hard < e_best {
                            q_best = q_hard;
                            e_best = e_hard;
                        }
                    }
                    (idx, q_best, e_best)
                })
                .collect();

            let mut lbfgs_coords = Vec::with_capacity(polished.len());
            for (idx, q_done, e_done) in polished {
                if e_done.is_finite() && e_done < e_refined[idx] {
                    q_refined[idx] = q_done;
                    e_refined[idx] = e_done;
                }
                lbfgs_coords.push(self.manifold.forward(&q_refined[idx]));
            }
            return (q_refined, e_refined, lbfgs_coords);
        }

        // Soft-to-Hard Annealed Two-Phase L-BFGS (Phase 3A Soft + Phase 3B Hard with Anchor + Exact Finish)
        let soft_w = self.build_soft_phase_weights();
        let hard_w = self.build_hard_phase_weights();

        let e_soft_init_all: Vec<f64> = q_candidates
            .par_iter()
            .map(|q| self.evaluate_state_with_grad(q, false, Some(&soft_w), false).1)
            .collect();

        let rank_scores: Vec<f64> = (0..q_candidates.len())
            .map(|i| e_candidates[i].min(e_soft_init_all[i]))
            .collect();
        let top_indices = select_diverse_top_indices(
            &coords_all,
            &rank_scores,
            top_k,
            rmsd_lbfgs_thresh,
        );

        let polished: Vec<(usize, Vec<f64>, f64)> = top_indices
            .par_iter()
            .map(|&idx| {
                let q_init = &q_candidates[idx];
                let (_, e_std_init, _) = self.evaluate_state_with_grad(q_init, false, None, false);
                let (_, e_soft_init, _) =
                    self.evaluate_state_with_grad(q_init, false, Some(&soft_w), false);
                let (_, e_hard_init, _) =
                    self.evaluate_state_with_grad(q_init, false, Some(&hard_w), false);

                let (q_soft_cand, e_soft_after) = if cfg.lbfgs_soft_steps > 0 {
                    self.run_lbfgs_single(q_init, cfg.lbfgs_soft_steps, |q_in, ng| {
                        let (_, e, g) =
                            self.evaluate_state_with_grad(q_in, false, Some(&soft_w), ng);
                        (e, g)
                    })
                } else {
                    (q_init.clone(), e_soft_init)
                };

                let q_soft_ref = if e_soft_after.is_finite() && e_soft_after <= e_soft_init + 1e-4 {
                    q_soft_cand
                } else {
                    q_init.clone()
                };
                let coords_soft_ref = self.manifold.forward(&q_soft_ref);
                let n_atoms_f = (coords_soft_ref.len().max(1)) as f64;

                let (q_done, _) = if cfg.lbfgs_hard_steps > 0 {
                    self.run_lbfgs_single(&q_soft_ref, cfg.lbfgs_hard_steps, |q_in, ng| {
                        let lig_coords = self.manifold.forward(q_in);
                        let (bd, mut atom_grads) = self.scoring_fn.evaluate_detailed_with_grad(
                            &lig_coords,
                            Some(&hard_w),
                            self.pocket_center,
                            ng,
                        );
                        let mut coord_disp_sq = 0.0_f64;
                        for i in 0..lig_coords.len() {
                            let d = sub3(lig_coords[i], coords_soft_ref[i]);
                            coord_disp_sq += dot3(d, d);
                            if ng {
                                atom_grads[i] =
                                    add3(atom_grads[i], scale3(d, 0.50 / n_atoms_f));
                            }
                        }
                        coord_disp_sq /= n_atoms_f;
                        let mut q_tr_disp_sq = 0.0_f64;
                        for j in 0..3 {
                            let dq = q_in[j] - q_soft_ref[j];
                            q_tr_disp_sq += dq * dq;
                        }
                        let anchor_term = 0.25 * coord_disp_sq + 0.05 * q_tr_disp_sq;
                        let mut grad_q = if ng {
                            self.manifold.backward_from_atom_grads(q_in, &atom_grads)
                        } else {
                            Vec::new()
                        };
                        if ng {
                            for j in 0..3 {
                                grad_q[j] += 0.10 * (q_in[j] - q_soft_ref[j]);
                            }
                        }
                        (bd.total + anchor_term, grad_q)
                    })
                } else {
                    (q_soft_ref.clone(), e_hard_init)
                };

                let (q_exact_direct, _) = self.run_lbfgs_single(&q_done, 12, |q_in, ng| {
                    let (_, e, g) = self.evaluate_state_with_grad(q_in, false, None, ng);
                    (e, g)
                });

                let mut best_q_cand = q_init.clone();
                let mut best_hard_e = e_hard_init;
                let mut best_std_e = e_std_init;

                for q_test in [&q_soft_ref, &q_done, &q_exact_direct] {
                    let (_, eh, _) =
                        self.evaluate_state_with_grad(q_test, false, Some(&hard_w), false);
                    let (_, estd, _) = self.evaluate_state_with_grad(q_test, false, None, false);
                    if eh.is_finite() && estd.is_finite() && (eh < best_hard_e || estd < best_std_e)
                    {
                        best_q_cand.clone_from(q_test);
                        best_hard_e = best_hard_e.min(eh);
                        best_std_e = best_std_e.min(estd);
                    }
                }

                (idx, best_q_cand, best_std_e.min(best_hard_e))
            })
            .collect();

        let mut lbfgs_coords = Vec::with_capacity(polished.len());
        for (idx, q_best, e_best) in polished {
            q_refined[idx] = q_best;
            e_refined[idx] = e_best;
            lbfgs_coords.push(self.manifold.forward(&q_refined[idx]));
        }
        (q_refined, e_refined, lbfgs_coords)
    }

    /// Runs full Multi-Temperature Basin-Hopping BPMC + Batched 3D-Grid ADADELTA +
    /// Diverse Top-32 Pairwise ADADELTA Bridge + Diverse Top-16 L-BFGS + RMSD NMS clustering.
    pub fn optimize(
        &self,
        q_lig_seeds: &[Vec<f64>],
    ) -> (Vec<Vec<[f64; 3]>>, Vec<f64>, Vec<Vec<f64>>) {
        let (poses, energies, q_states, _, _) = self.optimize_with_archive(q_lig_seeds);
        (poses, energies, q_states)
    }

    /// Runs full optimization while returning both the clustered top poses and the full
    /// archive of converged low-energy walker coordinates and L-BFGS refined trajectory poses.
    pub fn optimize_with_archive(
        &self,
        q_lig_seeds: &[Vec<f64>],
    ) -> (
        Vec<Vec<[f64; 3]>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<Vec<[f64; 3]>>,
        Vec<Vec<[f64; 3]>>,
    ) {
        let (p, e, q, wa, lc, _) = self.optimize_with_archive_and_provenance(q_lig_seeds);
        (p, e, q, wa, lc)
    }

    /// Runs full optimization while returning exact creation-time originating walker slot indices (`0..b`)
    /// for every surviving NMS pose (`NATIVE-S03-PROV-01` & `NATIVE-S03-PROV-02`).
    pub fn optimize_with_archive_and_provenance(
        &self,
        q_lig_seeds: &[Vec<f64>],
    ) -> (
        Vec<Vec<[f64; 3]>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<Vec<[f64; 3]>>,
        Vec<Vec<[f64; 3]>>,
        Vec<u32>,
    ) {
        let cfg = &self.config;
        let b = q_lig_seeds.len();
        let d = self.manifold.dim();

        let (mut q_curr, mut e_curr) =
            self.batched_adadelta_relax(q_lig_seeds, cfg.adadelta_steps, true, None);
        let mut q_global_best = q_curr.clone();
        let mut e_global_best = e_curr.clone();
        let mut slot_walker_id: Vec<u32> = (0..b as u32).collect();

        let mut lig_centroid = [0.0_f64; 3];
        let n_lig = self.scoring_fn.ligand.num_atoms().max(1);
        for &p in &self.scoring_fn.ligand.coords_ref {
            lig_centroid = add3(lig_centroid, p);
        }
        lig_centroid = scale3(lig_centroid, 1.0 / (n_lig as f64));
        let p_center = self.pocket_center.unwrap_or(lig_centroid);
        let fib_24 = fibonacci_sphere_rays(24);
        let golden_conj = 0.618_033_988_749_894_9_f64;

        let mut rng = DeterministicRng::new(202605);
        let steps_per_cycle = (cfg.adadelta_steps / 2).max(20);
        let mut hop_counter = 0_usize;
        let mut branch = crate::core_branch::BranchSearch::new(&self.scoring_fn.ligand, &self.scoring_fn.receptor);

        for cycle in 0..cfg.bpmc_cycles {
            let mut q_mut = q_curr.clone();
            let mut branch_moves: Vec<Option<crate::core_branch::Move>> = (0..b).map(|_| None).collect();
            let temp_factor = (1.0 - 0.20 * (cycle as f64)).max(0.35);

            // Detect duplicate walkers (< 0.70 A) and rank walkers by energy for multi-temp hopping
            let coords_curr: Vec<Vec<[f64; 3]>> = q_curr
                .par_iter()
                .map(|q| self.manifold.forward(q))
                .collect();
            let mut order_curr: Vec<usize> = (0..b).collect();
            order_curr.sort_by(|&i, &j| {
                e_curr[i]
                    .partial_cmp(&e_curr[j])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut is_duplicate = vec![false; b];
            let mut unique_reps: Vec<usize> = Vec::with_capacity(b);
            let inv_atoms = 1.0 / (n_lig as f64);
            for &idx in &order_curr {
                let c_i = &coords_curr[idx];
                let dup = unique_reps.iter().any(|&rep| {
                    let c_r = &coords_curr[rep];
                    let sum_sq: f64 = c_i
                        .iter()
                        .zip(c_r.iter())
                        .map(|(&a, &b)| {
                            let diff = sub3(a, b);
                            dot3(diff, diff)
                        })
                        .sum();
                    (sum_sq * inv_atoms).sqrt() < 0.70
                });
                if dup {
                    is_duplicate[idx] = true;
                } else {
                    unique_reps.push(idx);
                }
            }

            let mut rank_of = vec![0_usize; b];
            for (rk, &idx) in order_curr.iter().enumerate() {
                rank_of[idx] = rk;
            }
            let high_e_cutoff = (b * 7) / 10;

            for w_idx in 0..b {
                let rk = rank_of[w_idx];
                let do_subpocket_hop =
                    (is_duplicate[w_idx] || rk >= high_e_cutoff) && !self.subpocket_centers.is_empty();

                if do_subpocket_hop {
                    let sub_idx = hop_counter % self.subpocket_centers.len();
                    let sub_c = self.subpocket_centers[sub_idx];
                    let alpha_b = [0.0, 0.35, 0.65, 1.0][(hop_counter / self.subpocket_centers.len().max(1)) % 4];
                    let eff_c = add3(scale3(p_center, 1.0 - alpha_b), scale3(sub_c, alpha_b));
                    let base_r = sub3(eff_c, lig_centroid);
                    for j in 0..3 {
                        q_mut[w_idx][j] = base_r[j] + 0.65 * rng.randn();
                    }
                    let ax = fib_24[hop_counter % 24];
                    let ang = (((hop_counter as f64) * golden_conj).fract() * 2.0 - 1.0) * PI;
                    let om = scale3(ax, ang);
                    q_mut[w_idx][3] = om[0];
                    q_mut[w_idx][4] = om[1];
                    q_mut[w_idx][5] = om[2];
                    if d > 6 {
                        let m_all = d - 6;
                        if !self.conformer_thetas.is_empty() {
                            let c_th = &self.conformer_thetas[hop_counter % self.conformer_thetas.len()];
                            for k in 0..m_all.min(c_th.len()) {
                                q_mut[w_idx][6 + k] = wrap_angle(c_th[k] + 0.20 * rng.randn());
                            }
                        } else {
                            for k in 0..m_all {
                                q_mut[w_idx][6 + k] = wrap_angle(q_mut[w_idx][6 + k] + 1.25 * rng.randn());
                            }
                        }
                    }
                    hop_counter += 1;
                } else {
                    let rank_frac = (rk as f64) / (b.max(1) as f64);
                    let walker_temp = temp_factor * (0.70 + 0.70 * rank_frac);
                    for j in 0..3 {
                        q_mut[w_idx][j] += (0.45 * walker_temp) * rng.randn();
                    }
                    for j in 3..6 {
                        q_mut[w_idx][j] += (0.35 * walker_temp) * rng.randn();
                    }
                    if d > 6 {
                        let m_all = d - 6;
                        let prob = (1.5 + 0.5 * rank_frac) / (m_all.max(1) as f64);
                        for k in 0..m_all {
                            if rng.next_f64() < prob {
                                q_mut[w_idx][6 + k] =
                                    wrap_angle(q_mut[w_idx][6 + k] + 1.1 * walker_temp * rng.randn());
                            }
                        }
                    }
                }
                // Generate the normal proposal above to preserve the original RNG stream.
                if w_idx % 4 == 0 && !do_subpocket_hop {
                    if let Some(search) = &mut branch {
                        branch_moves[w_idx] = search.propose(self.manifold, &q_curr[w_idx],
                            &coords_curr[w_idx], w_idx, cycle, &mut q_mut[w_idx]);
                    }
                }
            }

            let (q_trial, e_trial) =
                self.batched_adadelta_relax(&q_mut, steps_per_cycle, true, None);

            for w_idx in 0..b {
                let delta_e = e_trial[w_idx] - e_curr[w_idx];
                let eff_kt = if is_duplicate[w_idx] || rank_of[w_idx] >= high_e_cutoff {
                    cfg.kt_temperature * 1.8
                } else {
                    cfg.kt_temperature
                };
                let accept_prob = (-delta_e / eff_kt).min(0.0).reference_exp();
                let u_rand = rng.next_f64();
                let accepted = delta_e < 0.0 || u_rand < accept_prob;
                if let (Some(search),Some(m)) = (&mut branch, &branch_moves[w_idx]) {
                    search.observe(m, &coords_curr[w_idx], &self.manifold.forward(&q_trial[w_idx]),
                        accepted, "track1", w_idx, cycle);
                }
                if accepted {
                    q_curr[w_idx] = q_trial[w_idx].clone();
                    e_curr[w_idx] = e_trial[w_idx];
                }
                if e_trial[w_idx] < e_global_best[w_idx] {
                    q_global_best[w_idx] = q_trial[w_idx].clone();
                    e_global_best[w_idx] = e_trial[w_idx];
                }
            }
        }

        if let Some(search) = &branch {search.report("track1");}
        let mut walker_archive: Vec<Vec<[f64; 3]>>;

        // Merge distinct low-energy basins from final q_curr into duplicate slots of q_global_best
        {
            let coords_gbest: Vec<Vec<[f64; 3]>> = q_global_best
                .par_iter()
                .map(|q| self.manifold.forward(q))
                .collect();
            let coords_curr_end: Vec<Vec<[f64; 3]>> = q_curr
                .par_iter()
                .map(|q| self.manifold.forward(q))
                .collect();
            let mut g_ord: Vec<usize> = (0..b).collect();
            g_ord.sort_by(|&i, &j| {
                e_global_best[i]
                    .partial_cmp(&e_global_best[j])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Record pre-deduplication BPMC walker basin convergence archive
            let min_e_gbest = e_global_best
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            walker_archive = g_ord
                .iter()
                .take(96.min(b))
                .filter(|&&idx| {
                    e_global_best[idx].is_finite() && e_global_best[idx] <= min_e_gbest + 8.5
                })
                .map(|&idx| coords_gbest[idx].clone())
                .collect();

            let mut g_reps: Vec<usize> = Vec::with_capacity(b);
            let mut g_dups: Vec<usize> = Vec::new();
            let inv_atoms = 1.0 / (n_lig as f64);
            for &idx in &g_ord {
                let c_i = &coords_gbest[idx];
                let dup = g_reps.iter().any(|&r| {
                    let c_r = &coords_gbest[r];
                    let s: f64 = c_i
                        .iter()
                        .zip(c_r.iter())
                        .map(|(&a, &b)| {
                            let df = sub3(a, b);
                            dot3(df, df)
                        })
                        .sum();
                    (s * inv_atoms).sqrt() < 0.85
                });
                if dup {
                    g_dups.push(idx);
                } else {
                    g_reps.push(idx);
                }
            }
            g_dups.reverse();
            let mut dup_ptr = 0_usize;
            for w_idx in 0..b {
                if dup_ptr >= g_dups.len() {
                    break;
                }
                let c_cand = &coords_curr_end[w_idx];
                let distinct = g_reps.iter().all(|&r| {
                    let c_r = &coords_gbest[r];
                    let s: f64 = c_cand
                        .iter()
                        .zip(c_r.iter())
                        .map(|(&a, &b)| {
                            let df = sub3(a, b);
                            dot3(df, df)
                        })
                        .sum();
                    (s * inv_atoms).sqrt() >= 1.15
                });
                if distinct {
                    let dst = g_dups[dup_ptr];
                    if e_curr[w_idx] < e_global_best[dst] + 3.5 {
                        q_global_best[dst] = q_curr[w_idx].clone();
                        e_global_best[dst] = e_curr[w_idx];
                        slot_walker_id[dst] = w_idx as u32;
                        dup_ptr += 1;
                    }
                }
            }
        }

        // Preserve top metal-chelation seeds before pairwise bridge
        if self.scoring_fn.has_metal_site && b >= 16 {
            let e_seeds_exact: Vec<f64> = q_lig_seeds
                .par_iter()
                .map(|q| self.evaluate_state_with_grad(q, false, None, false).1)
                .collect();
            let e_gbest_exact: Vec<f64> = q_global_best
                .par_iter()
                .map(|q| self.evaluate_state_with_grad(q, false, None, false).1)
                .collect();

            let n_seed_keep = (b / 4).min(12);
            let mut seed_ord: Vec<usize> = (0..b).collect();
            seed_ord.sort_by(|&i, &j| {
                e_seeds_exact[i]
                    .partial_cmp(&e_seeds_exact[j])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut gbest_ord: Vec<usize> = (0..b).collect();
            gbest_ord.sort_by(|&i, &j| {
                e_gbest_exact[j]
                    .partial_cmp(&e_gbest_exact[i])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let min_eg = e_global_best
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            for k in 0..n_seed_keep {
                let dst = gbest_ord[k];
                let src = seed_ord[k];
                q_global_best[dst] = q_lig_seeds[src].clone();
                e_global_best[dst] = min_eg - 1.0;
                slot_walker_id[dst] = src as u32;
            }
        }

        let (q_bridged, e_exact_all) =
            self.pairwise_adadelta_refine_top_k(&q_global_best, &e_global_best);
        let (q_polished, _, lbfgs_coords) = self.lbfgs_refine_top_k(&q_bridged, &e_exact_all);
        for lc in &lbfgs_coords {
            walker_archive.push(lc.clone());
        }

        let hard_w = if cfg.enable_soft_to_hard_annealing {
            Some(self.build_hard_phase_weights())
        } else {
            None
        };

        let eval_final: Vec<(Vec<[f64; 3]>, f64)> = q_polished
            .par_iter()
            .map(|q| {
                let (coords, e_std, _) = self.evaluate_state_with_grad(q, false, None, false);
                let e_rank = if let Some(ref hw) = hard_w {
                    let (_, e_h, _) = self.evaluate_state_with_grad(q, false, Some(hw), false);
                    e_std.min(e_h)
                } else {
                    e_std
                };
                (coords, e_rank)
            })
            .collect();

        let coords_all: Vec<Vec<[f64; 3]>> = eval_final.iter().map(|x| x.0.clone()).collect();
        let e_cluster_rank: Vec<f64> = eval_final.iter().map(|x| x.1).collect();

        let (poses_nms, e_nms, q_nms, keep_nms) = nms_pose_clustering_with_indices(
            &coords_all,
            &e_cluster_rank,
            &q_polished,
            cfg.rmsd_cluster_cutoff.min(1.15),
            24,
        );
        let nms_walker_slots: Vec<u32> = keep_nms
            .iter()
            .map(|&idx| slot_walker_id.get(idx).copied().unwrap_or(idx as u32))
            .collect();
        (poses_nms, e_nms, q_nms, walker_archive, lbfgs_coords, nms_walker_slots)
    }

    /// Computes `(min_rel_inter_vdw, min_rel_intra_vdw)` using Bondi vdW radii (including outer-shell
    /// receptor heavy atoms, excluding metal ions for intermolecular contacts, and checking both
    /// `topo_dist >= 4` Bondi sums and `1-5` distance-geometry lower bounds for intramolecular contacts).
    pub fn compute_min_rel_vdw(&self, pose: &[[f64; 3]]) -> (f64, f64) {
        let lig = &self.scoring_fn.ligand;
        let rec = &self.scoring_fn.receptor;
        let mut min_rel_inter = f64::INFINITY;
        for (i, &lp) in pose.iter().enumerate() {
            if lig.is_metal[i] {
                continue;
            }
            let r_l = lig.bondi_radii[i];
            for (a, &rp) in rec.coords_ref.iter().enumerate() {
                if rec.is_metal[a] {
                    continue;
                }
                let d = norm3(sub3(lp, rp));
                let rel = d / (r_l + rec.bondi_radii[a]).max(1e-6);
                if rel < min_rel_inter {
                    min_rel_inter = rel;
                }
            }
            for (a, &rp) in rec.outer_coords_ref.iter().enumerate() {
                if rec.outer_is_metal.get(a).copied().unwrap_or(false) {
                    continue;
                }
                let r_rec = rec.outer_bondi_radii.get(a).copied().unwrap_or(1.70);
                let d = norm3(sub3(lp, rp));
                let rel = d / (r_l + r_rec).max(1e-6);
                if rel < min_rel_inter {
                    min_rel_inter = rel;
                }
            }
        }
        let mut min_rel_intra = f64::INFINITY;
        for &[u, v] in &lig.nonbonded_pairs {
            if lig.topo_dist[u][v] >= 4 {
                let d = norm3(sub3(pose[u], pose[v]));
                let rel = d / (lig.bondi_radii[u] + lig.bondi_radii[v]).max(1e-6);
                if rel < min_rel_intra {
                    min_rel_intra = rel;
                }
            }
        }
        for ([u, v], d_dg_lower) in lig.constrained_15_dg_pairs() {
            let d = norm3(sub3(pose[u], pose[v]));
            let rel = d / d_dg_lower.max(1e-6);
            if rel < min_rel_intra {
                min_rel_intra = rel;
            }
        }
        (min_rel_inter, min_rel_intra)
    }

    /// Targeted post-trajectory PoseBusters clash-relief polish.
    /// Poses that already satisfy `min_rel_inter_vdw >= 0.755` and `min_rel_intra_vdw >= 0.715`
    /// (without amide torsion distortion) are left 100% untouched.
    pub fn polish_posebusters_clashes(
        &self,
        poses: &mut [Vec<[f64; 3]>],
        energies: &mut [f64],
        q_states: &mut [Vec<f64>],
    ) {
        if crate::seeder::get_ablation_mode() == 3 {
            return;
        }
        let n = poses.len().min(energies.len()).min(q_states.len());
        if n == 0 {
            return;
        }
        let lig = &self.scoring_fn.ligand;
        let rec = &self.scoring_fn.receptor;
        let n_atoms = lig.num_atoms();
        let n_atoms_f = (n_atoms.max(1)) as f64;
        let mut is_c_eq_o = vec![false; n_atoms];
        for (b_idx, &[u, v]) in lig.bond_pairs.iter().enumerate() {
            if lig.bond_orders.get(b_idx).copied().unwrap_or(1) == 2 {
                if lig.atomic_numbers[u] == 6 && lig.atomic_numbers[v] == 8 {
                    is_c_eq_o[u] = true;
                } else if lig.atomic_numbers[v] == 6 && lig.atomic_numbers[u] == 8 {
                    is_c_eq_o[v] = true;
                }
            }
        }
        let amide_bonds: Vec<usize> = lig
            .rotatable_bonds
            .iter()
            .enumerate()
            .filter_map(|(b, spec)| {
                let u = spec.pivot_u;
                let v = spec.pivot_v;
                if (is_c_eq_o[u] && lig.atomic_numbers[v] == 7)
                    || (is_c_eq_o[v] && lig.atomic_numbers[u] == 7)
                {
                    Some(b)
                } else {
                    None
                }
            })
            .collect();
        let oh_csp3_pairs = lig.acyclic_oh_csp3_pairs();
        let dg15_pairs = lig.constrained_15_dg_pairs();

        let run_clash_polish_pass =
            |q_init: &[f64], coords_anchor: &[[f64; 3]], steps: usize, k_scale: f64, w_anc: f64, oh_ch_clash: bool, amide_clash: bool| -> Vec<f64> {
                let (q_pol, _) = self.run_lbfgs_single(q_init, steps, |q_in, ng| {
                    let lig_coords = self.manifold.forward(q_in);
                    let (bd, mut atom_grads) = self.scoring_fn.evaluate_detailed_with_grad(
                        &lig_coords,
                        None,
                        self.pocket_center,
                        ng,
                    );
                    let mut e_clash = 0.0_f64;
                    // Analytical Bondi intermolecular clash relief (< 0.768 * (R_l + R_r)) across inner + outer receptor shells
                    for (i, &lp) in lig_coords.iter().enumerate() {
                        if lig.is_metal[i] {
                            continue;
                        }
                        let r_l = lig.bondi_radii[i];
                        for (a, &rp) in rec.coords_ref.iter().enumerate() {
                            if rec.is_metal[a] {
                                continue;
                            }
                            let d_min = 0.768 * (r_l + rec.bondi_radii[a]);
                            let diff = sub3(lp, rp);
                            let d2 = dot3(diff, diff);
                            if d2 < d_min * d_min {
                                let d = d2.sqrt().max(1e-6);
                                let pen = d_min - d;
                                e_clash += (120.0 * k_scale) * pen * pen;
                                if ng {
                                    let g_mag = -(240.0 * k_scale) * pen / d;
                                    atom_grads[i] = add3(atom_grads[i], scale3(diff, g_mag));
                                }
                            }
                        }
                        for (a, &rp) in rec.outer_coords_ref.iter().enumerate() {
                            if rec.outer_is_metal.get(a).copied().unwrap_or(false) {
                                continue;
                            }
                            let r_rec = rec.outer_bondi_radii.get(a).copied().unwrap_or(1.70);
                            let d_min = 0.768 * (r_l + r_rec);
                            let diff = sub3(lp, rp);
                            let d2 = dot3(diff, diff);
                            if d2 < d_min * d_min {
                                let d = d2.sqrt().max(1e-6);
                                let pen = d_min - d;
                                e_clash += (140.0 * k_scale) * pen * pen;
                                if ng {
                                    let g_mag = -(280.0 * k_scale) * pen / d;
                                    atom_grads[i] = add3(atom_grads[i], scale3(diff, g_mag));
                                }
                            }
                        }
                    }
                    // Analytical Bondi intramolecular 1-5+ clash relief (< 0.728 * (R_u + R_v))
                    for &[u, v] in &lig.nonbonded_pairs {
                        if lig.topo_dist[u][v] >= 4 {
                            let d_min = 0.728 * (lig.bondi_radii[u] + lig.bondi_radii[v]);
                            let diff = sub3(lig_coords[u], lig_coords[v]);
                            let d2 = dot3(diff, diff);
                            if d2 < d_min * d_min {
                                let d = d2.sqrt().max(1e-6);
                                let pen = d_min - d;
                                e_clash += (100.0 * k_scale) * pen * pen;
                                if ng {
                                    let g_vec = scale3(diff, -(200.0 * k_scale) * pen / d);
                                    atom_grads[u] = add3(atom_grads[u], g_vec);
                                    atom_grads[v] = sub3(atom_grads[v], g_vec);
                                }
                            }
                        }
                    }
                    // Analytical 1-5 distance-geometry lower-bound clash relief (< 0.745 * d_dg_lower)
                    for &([u, v], d_dg_lower) in &dg15_pairs {
                        let d_min = 0.745 * d_dg_lower;
                        let diff = sub3(lig_coords[u], lig_coords[v]);
                        let d2 = dot3(diff, diff);
                        if d2 < d_min * d_min {
                            let d = d2.sqrt().max(1e-6);
                            let pen = d_min - d;
                            e_clash += (120.0 * k_scale) * pen * pen;
                            if ng {
                                let g_vec = scale3(diff, -(240.0 * k_scale) * pen / d);
                                atom_grads[u] = add3(atom_grads[u], g_vec);
                                atom_grads[v] = sub3(atom_grads[v], g_vec);
                            }
                        }
                    }
                    // Analytical acyclic sp3-hydroxyl to sp3-CH hydrogen-envelope relief (< 3.16 A)
                    if oh_ch_clash {
                        for &[u, v] in &oh_csp3_pairs {
                            let d_min = 3.16_f64;
                            let diff = sub3(lig_coords[u], lig_coords[v]);
                            let d2 = dot3(diff, diff);
                            if d2 < d_min * d_min {
                                let d = d2.sqrt().max(1e-6);
                                let pen = d_min - d;
                                e_clash += (85.0 * k_scale) * pen * pen;
                                if ng {
                                    let g_vec = scale3(diff, -(170.0 * k_scale) * pen / d);
                                    atom_grads[u] = add3(atom_grads[u], g_vec);
                                    atom_grads[v] = sub3(atom_grads[v], g_vec);
                                }
                            }
                        }
                    }
                    // Gentle coordinate anchor so only clashing atoms shift locally
                    let mut disp_sq = 0.0_f64;
                    for i in 0..lig_coords.len() {
                        let d_vec = sub3(lig_coords[i], coords_anchor[i]);
                        disp_sq += dot3(d_vec, d_vec);
                        if ng {
                            atom_grads[i] =
                                add3(atom_grads[i], scale3(d_vec, (2.0 * w_anc) / n_atoms_f));
                        }
                    }
                    disp_sq /= n_atoms_f;
                    let mut grad_q = if ng {
                        self.manifold.backward_from_atom_grads(q_in, &atom_grads)
                    } else {
                        Vec::new()
                    };
                    if amide_clash && ng {
                        for &b in &amide_bonds {
                            if (6 + b) < grad_q.len() {
                                grad_q[6 + b] = 0.0;
                            }
                        }
                    }
                    (bd.total + e_clash + w_anc * disp_sq, grad_q)
                });
                q_pol
            };

        let updates: Vec<Option<(usize, Vec<[f64; 3]>, f64, Vec<f64>)>> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let (rel_inter0, rel_intra0) = self.compute_min_rel_vdw(&poses[idx]);
                let amide_clash = rel_intra0 < 0.85
                    && amide_bonds
                        .iter()
                        .any(|&b| wrap_angle(q_states[idx][6 + b]).abs() > 0.30);
                let min_oh_ch0 = oh_csp3_pairs
                    .iter()
                    .map(|&[u, v]| norm3(sub3(poses[idx][u], poses[idx][v])))
                    .fold(f64::INFINITY, f64::min);
                let oh_ch_clash = min_oh_ch0 < 3.05;
                if rel_inter0 >= 0.755 && rel_intra0 >= 0.715 && !amide_clash && !oh_ch_clash {
                    return None;
                }
                let mut q_start = q_states[idx].clone();
                if amide_clash {
                    for &b in &amide_bonds {
                        if wrap_angle(q_start[6 + b]).abs() > 0.30 {
                            q_start[6 + b] = 0.0;
                        }
                    }
                }
                let coords_anchor = self.manifold.forward(&q_start);
                let n_pol_steps = if oh_ch_clash { 32 } else { 24 };
                let w_anc0 = if oh_ch_clash { 0.08 } else { 0.15 };
                let mut q_pol = run_clash_polish_pass(
                    &q_start,
                    &coords_anchor,
                    n_pol_steps,
                    1.0,
                    w_anc0,
                    oh_ch_clash,
                    amide_clash,
                );
                let mut coords_pol = self.manifold.forward(&q_pol);
                let (mut rel_inter1, mut rel_intra1) = self.compute_min_rel_vdw(&coords_pol);

                // Second stronger pass if outer-shell or 1-5 DG clash remains below safety threshold
                if rel_inter1 < 0.755 || rel_intra1 < 0.715 {
                    let q_pol2 = run_clash_polish_pass(
                        &q_pol,
                        &coords_anchor,
                        36,
                        2.2,
                        0.03,
                        oh_ch_clash,
                        amide_clash,
                    );
                    let coords_pol2 = self.manifold.forward(&q_pol2);
                    let (ri2, ra2) = self.compute_min_rel_vdw(&coords_pol2);
                    if (ri2 - 0.75).min(ra2 - 0.71) > (rel_inter1 - 0.75).min(rel_intra1 - 0.71) {
                        q_pol = q_pol2;
                        coords_pol = coords_pol2;
                        rel_inter1 = ri2;
                        rel_intra1 = ra2;
                    }
                }

                // If an internal 1-5 DG clash is trapped near an eclipsed cis torsion stationary point,
                // test +/-0.85 rad torsion perturbations on rotatable bonds separating the clashing pair.
                if rel_intra1 < 0.715 && !dg15_pairs.is_empty() {
                    for &([u, v], d_dg_lower) in &dg15_pairs {
                        if norm3(sub3(coords_pol[u], coords_pol[v])) < 0.715 * d_dg_lower {
                            for (b_idx, spec) in lig.rotatable_bonds.iter().enumerate() {
                                let u_down = spec.downstream_indices.contains(&u);
                                let v_down = spec.downstream_indices.contains(&v);
                                if u_down != v_down && (6 + b_idx) < q_pol.len() {
                                    for &delta in &[0.85_f64, -0.85_f64, 1.45_f64, -1.45_f64] {
                                        let mut q_try = q_pol.clone();
                                        q_try[6 + b_idx] = wrap_angle(q_try[6 + b_idx] + delta);
                                        let q_try_pol = run_clash_polish_pass(
                                            &q_try,
                                            &coords_anchor,
                                            28,
                                            1.8,
                                            0.04,
                                            oh_ch_clash,
                                            amide_clash,
                                        );
                                        let c_try = self.manifold.forward(&q_try_pol);
                                        let (ri_t, ra_t) = self.compute_min_rel_vdw(&c_try);
                                        if ri_t >= 0.75
                                            && (ri_t - 0.75).min(ra_t - 0.71)
                                                > (rel_inter1 - 0.75).min(rel_intra1 - 0.71) + 1e-3
                                        {
                                            q_pol = q_try_pol;
                                            coords_pol = c_try;
                                            rel_inter1 = ri_t;
                                            rel_intra1 = ra_t;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let (_, e_std_pol, _) =
                    self.evaluate_state_with_grad(&q_pol, false, None, false);
                if !e_std_pol.is_finite() {
                    return None;
                }
                let min_oh_ch1 = oh_csp3_pairs
                    .iter()
                    .map(|&[u, v]| norm3(sub3(coords_pol[u], coords_pol[v])))
                    .fold(f64::INFINITY, f64::min);
                let margin0 = (rel_inter0 - 0.75).min(rel_intra0 - 0.71);
                let margin1 = (rel_inter1 - 0.75).min(rel_intra1 - 0.71);
                if (amide_clash && rel_inter1 >= 0.75 && rel_intra1 >= 0.71)
                    || (oh_ch_clash
                        && rel_inter1 >= 0.75
                        && rel_intra1 >= 0.71
                        && min_oh_ch1 > min_oh_ch0 + 0.05)
                    || margin1 > margin0 + 1e-4
                {
                    let e_out = e_std_pol;
                    Some((idx, coords_pol, e_out, q_pol))
                } else {
                    None
                }
            })
            .collect();

        for upd in updates.into_iter().flatten() {
            let (idx, c_new, e_new, q_new) = upd;
            poses[idx] = c_new;
            energies[idx] = e_new;
            q_states[idx] = q_new;
        }
    }

    /// Staged Soft-to-Hard Exact Pairwise ADADELTA + Annealed L-BFGS for Principal-Axis Groove Seeds.
    pub fn optimize_hierarchical_groove(
        &self,
        q_groove_seeds: &[Vec<f64>],
        soft_adadelta_steps: usize,
        hard_adadelta_steps: usize,
    ) -> (Vec<Vec<[f64; 3]>>, Vec<f64>, Vec<Vec<f64>>) {
        let soft_w = self.build_soft_phase_weights();
        let (q_s1, _) =
            self.batched_adadelta_relax(q_groove_seeds, soft_adadelta_steps, false, Some(&soft_w));
        let (q_s2, e_s2) =
            self.batched_adadelta_relax(&q_s1, hard_adadelta_steps, false, None);
        let (q_s3, _, _) = self.lbfgs_refine_top_k(&q_s2, &e_s2);

        let eval_s3: Vec<(Vec<[f64; 3]>, f64)> = q_s3
            .par_iter()
            .map(|q| {
                let (c, e, _) = self.evaluate_state_with_grad(q, false, None, false);
                (c, e)
            })
            .collect();

        let poses_s3 = eval_s3.iter().map(|x| x.0.clone()).collect();
        let e_fin = eval_s3.iter().map(|x| x.1).collect();
        (poses_s3, e_fin, q_s3)
    }
}

#[cfg(test)]
mod vg02_arm_a_tests {
    use super::*;
    use crate::io::{parameterize_coordinates, MoleculeTopology};

    fn build_synthetic_receptor_and_ligand() -> (MoleculeTopology, MoleculeTopology, [f64; 3]) {
        let pocket_center = [0.0_f64, 0.0_f64, 0.0_f64];
        let rec_coords = vec![
            [-4.2, 0.0, 0.0],
            [4.2, 0.0, 0.0],
            [0.0, -4.2, 0.0],
            [0.0, 4.2, 0.0],
            [0.0, 0.0, -4.2],
            [0.0, 0.0, 4.2],
            [-3.0, -3.0, 0.0],
            [3.0, 3.0, 0.0],
        ];
        let rec_z = vec![6, 6, 8, 7, 6, 8, 6, 7];
        let rec = parameterize_coordinates(rec_coords, rec_z, None, None, None, None);

        let lig_coords = vec![
            [-1.8, -0.4, 0.1],
            [-0.4, 0.2, -0.1],
            [0.9, -0.3, 0.2],
            [2.2, 0.4, -0.2],
            [3.4, -0.2, 0.3],
        ];
        let lig_z = vec![8, 6, 6, 6, 7];
        let lig_bonds = vec![[0, 1], [1, 2], [2, 3], [3, 4]];
        let lig_rot = vec![[1, 2], [2, 3]];
        let lig = parameterize_coordinates(
            lig_coords,
            lig_z,
            Some(lig_bonds),
            Some(lig_rot),
            None,
            None,
        );
        (rec, lig, pocket_center)
    }

    #[test]
    fn vg02_arm_a_c1_adadelta_grid_budget_formula_and_exact_branch_untouched() {
        let cfg = OptimizerConfig::default();
        let c1_init_evals = cfg.adadelta_steps + 2;
        let c1_cycle_evals = (cfg.adadelta_steps / 2) + 2;
        let c1_total_per_walker = c1_init_evals + cfg.bpmc_cycles * c1_cycle_evals;
        assert_eq!(c1_init_evals, 52);
        assert_eq!(c1_cycle_evals, 27);
        assert_eq!(c1_total_per_walker, 133);

        let (rec, lig, center) = build_synthetic_receptor_and_ligand();
        let manifold = TorsionManifold::new(&lig, false);
        let weights = ScoringWeights::trajectory_defaults();
        let sf = KITE3ScoringFunction::new(rec, lig, Some(weights), Some(center));
        let opt = ManifoldDockingOptimizer::new(&manifold, &sf, cfg, None, Some(center));

        reset_eval_counters();
        let q0 = vec![vec![0.35, -0.25, 0.15, 0.10, -0.15, 0.08, 0.40, -0.55]];
        let (_qs, _es) = opt.batched_adadelta_relax(&q0, 10, false, None);
        let (g_cnt, gg_cnt, ex_cnt) = get_eval_counters();
        assert_eq!(g_cnt, 0);
        assert_eq!(gg_cnt, 0);
        assert_eq!(ex_cnt, 12);
    }

    #[test]
    fn vg02_arm_a_lbfgs_grid_strict_budget_and_descent() {
        let (rec, lig, center) = build_synthetic_receptor_and_ligand();
        let manifold = TorsionManifold::new(&lig, false);
        let weights = ScoringWeights::trajectory_defaults();
        let grid = TrilinearGrid::from_receptor(&rec, center, 22.0, 0.45, Some(&weights));
        let sf = KITE3ScoringFunction::new(rec, lig, Some(weights), Some(center));
        let cfg = OptimizerConfig::default();
        let opt = ManifoldDockingOptimizer::new(&manifold, &sf, cfg, Some(&grid), Some(center));

        let q_init_single = vec![1.35, -1.10, 0.85, 0.45, -0.35, 0.25, 3.80, -4.10];
        let (_, f0, _) = opt.evaluate_state_with_grad(&q_init_single, true, None, false);

        reset_eval_counters();
        let (q50, f50, used50, g_used50) = opt.run_lbfgs_grid_budgeted(&q_init_single, 52);
        let (g_cnt50, gg_cnt50, ex_cnt50) = get_eval_counters();
        assert!(used50 >= 1 && used50 <= 52, "used50={used50} exceeded 52");
        assert_eq!(used50, g_used50);
        assert_eq!(g_cnt50, used50 as u64);
        assert_eq!(gg_cnt50, g_used50 as u64);
        assert_eq!(ex_cnt50, 0);
        assert!(
            f50 < f0,
            "Expected L-BFGS grid energy descent: f50={f50} vs f0={f0}"
        );
        for &ang in &q50[6..] {
            assert!(
                (-PI..=PI).contains(&ang),
                "Torsion angle {ang} not wrapped to [-PI, PI]"
            );
        }

        reset_eval_counters();
        let (_q25, f25, used25, g_used25) = opt.run_lbfgs_grid_budgeted(&q_init_single, 27);
        let (g_cnt25, gg_cnt25, _) = get_eval_counters();
        assert!(used25 >= 1 && used25 <= 27, "used25={used25} exceeded 27");
        assert_eq!(used25, g_used25);
        assert_eq!(g_cnt25, used25 as u64);
        assert_eq!(gg_cnt25, g_used25 as u64);
        assert!(f25 < f0, "Expected L-BFGS 27-budget descent: f25={f25} vs f0={f0}");

        // Verify batched_adadelta_relax(..., num_steps, true, None) across multiple walkers
        let batch_q = vec![
            q_init_single.clone(),
            vec![-0.95, 0.80, -0.70, -0.30, 0.40, -0.20, 1.20, -1.10],
        ];
        reset_eval_counters();
        let (qs_b50, es_b50) = opt.batched_adadelta_relax(&batch_q, 50, true, None);
        let (g_b50, gg_b50, ex_b50) = get_eval_counters();
        assert_eq!(qs_b50.len(), 2);
        assert_eq!(es_b50.len(), 2);
        assert!(g_b50 <= 2 * 52, "Batch 50-step grid evals {g_b50} > 104");
        assert_eq!(g_b50, gg_b50);
        assert_eq!(ex_b50, 0);

        reset_eval_counters();
        let (_qs_b25, _es_b25) = opt.batched_adadelta_relax(&batch_q, 25, true, None);
        let (g_b25, gg_b25, ex_b25) = get_eval_counters();
        assert!(g_b25 <= 2 * 27, "Batch 25-step grid evals {g_b25} > 54");
        assert_eq!(g_b25, gg_b25);
        assert_eq!(ex_b25, 0);
    }
}
