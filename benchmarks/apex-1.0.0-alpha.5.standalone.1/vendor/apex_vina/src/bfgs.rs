//! Quasi-Newton BFGS local minimizer over `(6 + M)` torsion-tree coordinates
//! (`src/lib/bfgs.h` & `quasi_newton.cpp` in Vina / QuickVina 2.1 / GNINA v1.3.3).
//!
//! Supports:
//! - Optional `QVina_2.1` `VisitedHistory::interesting(x, f, g)` entry gate (`bfgs.h`).
//! - `LineSearchMode::FastArmijo` (Vina / QVina 2.1 backtracking Armijo line search).
//! - `LineSearchMode::AccurateQuadratic` (GNINA / smina quadratic-interpolated Armijo line search).

use crate::box_json::DockingBox;
use crate::grid::{eval_conf_and_grad, GridCache};
use crate::prep::{Conf, PreparedLigand, TreeScratch};
use crate::visited::VisitedHistory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineSearchMode {
    FastArmijo,
    AccurateQuadratic,
}

/// Reusable workspace for BFGS optimization (zero heap allocation inside MC loop).
pub struct BfgsWorkspace {
    pub scratch: TreeScratch,
    pub hess_inv: Vec<f64>,
    pub g: Vec<f64>,
    pub g_new: Vec<f64>,
    pub p: Vec<f64>,
    pub step: Vec<f64>,
    pub s: Vec<f64>,
    pub y: Vec<f64>,
    pub hy: Vec<f64>,
    pub x_param: Vec<f64>,
    pub dist_buf: Vec<(f64, usize)>,
}

impl BfgsWorkspace {
    pub fn new(lig: &PreparedLigand) -> Self {
        let d = 6 + lig.num_torsions();
        Self {
            scratch: TreeScratch::new(lig),
            hess_inv: vec![0.0; d * d],
            g: vec![0.0; d],
            g_new: vec![0.0; d],
            p: vec![0.0; d],
            step: vec![0.0; d],
            s: vec![0.0; d],
            y: vec![0.0; d],
            hy: vec![0.0; d],
            x_param: Vec::with_capacity(d),
            dist_buf: Vec::new(),
        }
    }

    fn reset_identity(&mut self, d: usize) {
        self.hess_inv.fill(0.0);
        for i in 0..d {
            self.hess_inv[i * d + i] = 1.0;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BfgsOutcome {
    pub energy: f64,
    pub steps_taken: usize,
    pub skipped_by_visited: bool,
}

/// Minimizes `conf` in place using BFGS for up to `max_steps` iterations.
/// When `visited` is `Some(tried)` (the `Policy::Qvina2` path), checks `tried.interesting(x0, f0, g0)`
/// at BFGS entry (`QVina_2.1` `bfgs.h`), recording `(x0, f0, g0)` and `(x_end, f_end, g_end)` into `tried`.
pub fn bfgs_minimize(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    conf: &mut Conf,
    max_steps: usize,
    line_mode: LineSearchMode,
    mut visited: Option<&mut VisitedHistory>,
    ws: &mut BfgsWorkspace,
) -> BfgsOutcome {
    let d = conf.dim();
    let mut f = eval_conf_and_grad(lig, grid, dbox, conf, &mut ws.scratch, &mut ws.g);
    if !f.is_finite() {
        return BfgsOutcome {
            energy: f,
            steps_taken: 0,
            skipped_by_visited: false,
        };
    }

    if let Some(tried) = visited.as_deref_mut() {
        conf.to_param_vec(&mut ws.x_param);
        let is_interesting = tried.interesting(&ws.x_param, f, &ws.g, &mut ws.dist_buf);
        if !is_interesting {
            return BfgsOutcome {
                energy: f,
                steps_taken: 0,
                skipped_by_visited: true,
            };
        }
        tried.add(&ws.x_param, f, &ws.g);
    }

    if max_steps == 0 {
        return BfgsOutcome {
            energy: f,
            steps_taken: 0,
            skipped_by_visited: false,
        };
    }

    ws.reset_identity(d);
    let mut steps_taken = 0usize;

    for _iter in 0..max_steps {
        let g_norm2: f64 = ws.g.iter().map(|&v| v * v).sum();
        if g_norm2 < 1e-8 || !g_norm2.is_finite() {
            break;
        }

        // p = -H * g
        for i in 0..d {
            let row = &ws.hess_inv[i * d..(i + 1) * d];
            let mut sum = 0.0;
            for j in 0..d {
                sum += row[j] * ws.g[j];
            }
            ws.p[i] = -sum;
        }

        let mut pg: f64 = ws.p.iter().zip(ws.g.iter()).map(|(&pi, &gi)| pi * gi).sum();
        if pg >= 0.0 || !pg.is_finite() {
            ws.reset_identity(d);
            for i in 0..d {
                ws.p[i] = -ws.g[i];
            }
            pg = -g_norm2;
        }

        // Cap overly large initial Newton step in translation/angle space so line search stays stable on steep clashes:
        let p_norm = ws.p.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if p_norm > 2.5 {
            let sc = 2.5 / p_norm;
            for v in &mut ws.p {
                *v *= sc;
            }
            pg *= sc;
        }

        // Line search (`FastArmijo` vs `AccurateQuadratic`)
        let c1 = 1e-4;
        let mut alpha = 1.0;
        let max_ls = match line_mode {
            LineSearchMode::FastArmijo => 6,
            LineSearchMode::AccurateQuadratic => 10,
        };
        let mut accepted: Option<(Conf, f64)> = None;

        for _ls in 0..max_ls {
            for i in 0..d {
                ws.step[i] = alpha * ws.p[i];
            }
            let mut cand = conf.clone();
            cand.apply_step(&ws.step);
            let f_try = eval_conf_and_grad(lig, grid, dbox, &cand, &mut ws.scratch, &mut ws.g_new);
            if f_try.is_finite() && f_try <= f + c1 * alpha * pg {
                accepted = Some((cand, f_try));
                break;
            }
            alpha = match line_mode {
                LineSearchMode::FastArmijo => 0.5 * alpha,
                LineSearchMode::AccurateQuadratic => {
                    // Safeguarded quadratic minimizer of phi(0)=f, phi'(0)=pg, phi(alpha)=f_try:
                    let denom = 2.0 * (f_try - f - alpha * pg);
                    if denom.is_finite() && denom > 1e-12 {
                        let a_quad = (-pg * alpha * alpha) / denom;
                        a_quad.clamp(0.15 * alpha, 0.65 * alpha)
                    } else {
                        0.5 * alpha
                    }
                }
            };
            if alpha < 1e-5 {
                break;
            }
        }

        let Some((next_conf, f_next)) = accepted else {
            // If curved direction failed, try one steepest-descent reset before terminating:
            if steps_taken > 0 {
                ws.reset_identity(d);
            }
            break;
        };

        for i in 0..d {
            ws.s[i] = alpha * ws.p[i];
            ws.y[i] = ws.g_new[i] - ws.g[i];
        }
        let ys: f64 = ws.y.iter().zip(ws.s.iter()).map(|(&yi, &si)| yi * si).sum();
        if ys > 1e-10 && ys.is_finite() {
            let rho = 1.0 / ys;
            // hy = H * y
            for i in 0..d {
                let row = &ws.hess_inv[i * d..(i + 1) * d];
                let mut sum = 0.0;
                for j in 0..d {
                    sum += row[j] * ws.y[j];
                }
                ws.hy[i] = sum;
            }
            let yhy: f64 = ws
                .y
                .iter()
                .zip(ws.hy.iter())
                .map(|(&yi, &hyi)| yi * hyi)
                .sum();
            let scale_ss = rho * (1.0 + rho * yhy);

            for i in 0..d {
                let si = ws.s[i];
                let hyi = ws.hy[i];
                let row = &mut ws.hess_inv[i * d..(i + 1) * d];
                for j in 0..d {
                    row[j] += scale_ss * si * ws.s[j] - rho * (hyi * ws.s[j] + si * ws.hy[j]);
                }
            }
        }

        *conf = next_conf;
        f = f_next;
        ws.g.copy_from_slice(&ws.g_new);
        steps_taken += 1;
    }

    if steps_taken > 0 {
        if let Some(tried) = visited {
            conf.to_param_vec(&mut ws.x_param);
            tried.add(&ws.x_param, f, &ws.g);
        }
    }

    BfgsOutcome {
        energy: f,
        steps_taken,
        skipped_by_visited: false,
    }
}
