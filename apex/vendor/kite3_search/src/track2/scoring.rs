//! Multi-Scale Differentiable Physicochemical & Probabilistic Scoring Engine for KITE3.
//!
//! Implements the KITE3 v0.5.0 scoring potential, analytical Cartesian atom-force gradients,
//! 3D precomputed trilinear grids with analytical spatial derivatives, directional lone-pair
//! hydrogen bonding, HYDE lipophilic/polar desolvation, Glide XP bilateral enclosure,
//! multi-modal Gaussian Mixture Density Network (MDN) statistical potentials, and
//! CandidatePoolReranker.

use apex_math::ReferenceMath;
use crate::io::MoleculeTopology;
use crate::manifold::{add3, cross3, dot3, norm3, scale3, sub3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const EMBEDDED_CALIBRATED_JSON: &str = include_str!("calibrated_weights.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringWeights {
    pub w_gauss: f64,
    pub sigma_vinardo: f64,
    pub w_repulsion: f64,
    pub w_hbond: f64,
    pub w_metal: f64,
    pub w_hydrophobic: f64,
    pub beta_enclosure: f64,
    pub w_polar_desolv: f64,
    pub w_electrostatic: f64,
    pub w_mdn: f64,
    pub mdn_short_range_scale: f64,
    pub w_pocket_burial: f64,
    pub w_internal_clash: f64,
    pub w_torsion_prior: f64,
    pub w_rot_entropy: f64,
    pub cutoff_angstrom: f64,
    pub use_directional_hbond: bool,
    #[serde(default = "default_true")]
    pub include_burial_in_total: bool,
    #[serde(default)]
    pub vdw_soft_allowance: f64,
    #[serde(default)]
    pub pocket_center_confinement: f64,
    #[serde(default = "default_w_pi_stacking")]
    pub w_pi_stacking: f64,
}

fn default_true() -> bool {
    true
}

fn default_w_pi_stacking() -> f64 {
    -0.85
}

impl Default for ScoringWeights {
    fn default() -> Self {
        Self {
            w_gauss: -0.068,
            sigma_vinardo: 0.88,
            w_repulsion: 0.76,
            w_hbond: -1.15,
            w_metal: -1.24929,
            w_hydrophobic: -0.07434,
            beta_enclosure: 1.44978,
            w_polar_desolv: 0.04933,
            w_electrostatic: 0.13018,
            w_mdn: 0.095,
            mdn_short_range_scale: 2.01364,
            w_pocket_burial: -0.22,
            w_internal_clash: 1.50,
            w_torsion_prior: 0.06,
            w_rot_entropy: 0.05846,
            cutoff_angstrom: 8.0,
            use_directional_hbond: true,
            include_burial_in_total: true,
            vdw_soft_allowance: 0.0,
            pocket_center_confinement: 0.0,
            w_pi_stacking: -0.85,
        }
    }
}

impl ScoringWeights {
    /// Returns trajectory physicochemical weights used during manifold search prior to pool reranking.
    pub fn trajectory_defaults() -> Self {
        Self {
            w_gauss: -0.045,
            sigma_vinardo: 0.80,
            w_repulsion: 0.80,
            w_hbond: -0.70,
            w_metal: -1.25,
            w_hydrophobic: -0.035,
            beta_enclosure: 0.85,
            w_polar_desolv: 0.080,
            w_electrostatic: 0.15,
            w_mdn: 0.030,
            mdn_short_range_scale: 1.0,
            w_pocket_burial: -0.165,
            w_internal_clash: 1.50,
            w_torsion_prior: 0.06,
            w_rot_entropy: 0.05846,
            cutoff_angstrom: 8.0,
            use_directional_hbond: true,
            include_burial_in_total: false,
            vdw_soft_allowance: 0.0,
            pocket_center_confinement: 0.0,
            w_pi_stacking: -0.85,
        }
    }

    pub fn from_calibrated_json(json_path: Option<&Path>) -> Self {
        let content = match json_path {
            Some(p) if p.exists() => {
                fs::read_to_string(p).unwrap_or_else(|_| EMBEDDED_CALIBRATED_JSON.to_string())
            }
            _ => EMBEDDED_CALIBRATED_JSON.to_string(),
        };
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
            let target = val.get("calibrated_weights").unwrap_or(&val);
            if let Ok(w) = serde_json::from_value::<ScoringWeights>(target.clone()) {
                return w;
            }
        }
        Self::default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolRerankerWeights {
    pub rep_buffer: f64,
    pub w_rep_soft: f64,
    pub w_rep_hard: f64,
    pub r_box0: f64,
    pub w_box: f64,
    pub r_box_outer: f64,
    pub w_box_outer: f64,
    pub r_cl0: f64,
    pub w_cl: f64,
    pub scale_gauss: f64,
    pub scale_hbond: f64,
    pub scale_lipo: f64,
    pub scale_desolv: f64,
    pub scale_mdn: f64,
    pub scale_internal: f64,
    pub w_torsion_prior: f64,
    pub w_hs_pol: f64,
    pub w_exp_pen: f64,
    #[serde(default = "default_scale_burial")]
    pub scale_burial: f64,
    #[serde(default = "default_scale_pi")]
    pub scale_pi: f64,
    #[serde(default = "default_scale_elec")]
    pub scale_elec: f64,
    #[serde(default = "default_w_polar_sat")]
    pub w_polar_sat: f64,
    #[serde(default = "default_w_unsat_polar")]
    pub w_unsat_polar: f64,
    #[serde(default = "default_w_hbond_res_diversity")]
    pub w_hbond_res_diversity: f64,
    #[serde(default = "default_w_contact_tightness")]
    pub w_contact_tightness: f64,
    #[serde(default = "default_w_burial_x_hbond")]
    pub w_burial_x_hbond: f64,
    #[serde(default = "default_w_burial_x_pi")]
    pub w_burial_x_pi: f64,
    #[serde(default = "default_w_cluster_entropy")]
    pub w_cluster_entropy: f64,
    #[serde(default = "default_w_track_consensus")]
    pub w_track_consensus: f64,
    #[serde(default = "default_w_basin_flatness")]
    pub w_basin_flatness: f64,
    #[serde(default = "default_w_constellation")]
    pub w_constellation: f64,
    #[serde(default = "default_w_apolar_buried_unsat")]
    pub w_apolar_buried_unsat: f64,
    #[serde(default = "default_w_apolar_tightness")]
    pub w_apolar_tightness: f64,
    #[serde(default = "default_w_polar_distinct_hb")]
    pub w_polar_distinct_hb: f64,
    #[serde(default = "default_w_flex_entropy")]
    pub w_flex_entropy: f64,
    #[serde(default = "default_alpha_size")]
    pub alpha_size: f64,
}

fn default_scale_burial() -> f64 {
    1.153523419346052
}

fn default_scale_pi() -> f64 {
    0.3824356200901967
}

fn default_scale_elec() -> f64 {
    1.3299034685938855
}

fn default_w_polar_sat() -> f64 {
    -0.9545628374779243
}

fn default_w_unsat_polar() -> f64 {
    2.2991839986355047
}

fn default_w_hbond_res_diversity() -> f64 {
    -0.08319676174593152
}

fn default_w_contact_tightness() -> f64 {
    -2.4649788014471423
}

fn default_w_burial_x_hbond() -> f64 {
    0.062341018997105035
}

fn default_w_burial_x_pi() -> f64 {
    -0.044246705534161296
}

fn default_w_cluster_entropy() -> f64 {
    0.0
}

fn default_w_track_consensus() -> f64 {
    0.0
}

fn default_w_basin_flatness() -> f64 {
    0.05
}

fn default_w_constellation() -> f64 {
    -0.000016307461067585043
}

fn default_w_apolar_buried_unsat() -> f64 {
    0.6705914717402576
}

fn default_w_apolar_tightness() -> f64 {
    -0.040483693875178105
}

fn default_w_polar_distinct_hb() -> f64 {
    0.0
}

fn default_w_flex_entropy() -> f64 {
    -0.3163547909523259
}

fn default_alpha_size() -> f64 {
    -0.01755688480809316
}

impl Default for PoolRerankerWeights {
    fn default() -> Self {
        Self {
            rep_buffer: 14.721918346121482,
            w_rep_soft: 0.8133023123416265,
            w_rep_hard: 1.1291635988223858,
            r_box0: 2.5500000000000025,
            w_box: 0.44999999999999996,
            r_box_outer: 4.080048039707458,
            w_box_outer: 1.2281365394347918,
            r_cl0: 1.6647040029674,
            w_cl: 0.35,
            scale_gauss: 2.144123749995345,
            scale_hbond: 0.5777991762623583,
            scale_lipo: 0.2517714265191003,
            scale_desolv: 2.4157242485169297,
            scale_mdn: 0.8903399708405,
            scale_internal: 1.8625996628579404,
            w_torsion_prior: 0.18,
            w_hs_pol: 1.233482186031834,
            w_exp_pen: -0.056451336435567046,
            scale_burial: 0.8861884867574722,
            scale_pi: 0.6129350278754293,
            scale_elec: 1.318084120228992,
            w_polar_sat: -1.0531993741758907,
            w_unsat_polar: 1.8749662540863423,
            w_hbond_res_diversity: -0.25677820312736194,
            w_contact_tightness: -2.0229939538676023,
            w_burial_x_hbond: 0.15630578921019023,
            w_burial_x_pi: 0.19912162453052634,
            w_cluster_entropy: 0.0,
            w_track_consensus: 0.0,
            w_basin_flatness: 0.05,
            w_constellation: -0.000016307461067585043,
            w_apolar_buried_unsat: 0.6705914717402576,
            w_apolar_tightness: -0.040483693875178105,
            w_polar_distinct_hb: 0.0,
            w_flex_entropy: -0.3163547909523259,
            alpha_size: -0.01755688480809316,
        }
    }
}

impl PoolRerankerWeights {
    pub fn from_calibrated_json(json_path: Option<&Path>) -> Self {
        let content = match json_path {
            Some(p) if p.exists() => {
                fs::read_to_string(p).unwrap_or_else(|_| EMBEDDED_CALIBRATED_JSON.to_string())
            }
            _ => EMBEDDED_CALIBRATED_JSON.to_string(),
        };
        let mut w_out = Self::default();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
            if let Some(target) = val.get("pool_reranker_weights") {
                if let Ok(w) = serde_json::from_value::<PoolRerankerWeights>(target.clone()) {
                    w_out = w;
                }
            }
        }
        if crate::seeder::get_ablation_mode() == 6 {
            w_out.w_polar_sat = 0.0;
            w_out.w_unsat_polar = 0.0;
        }
        w_out
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EnergyBreakdown {
    pub total: f64,
    pub steric_gauss: f64,
    pub steric_repulsion: f64,
    pub hbond: f64,
    pub hydrophobic_enclosure: f64,
    pub polar_desolvation: f64,
    pub electrostatic: f64,
    pub mdn_statistical: f64,
    pub internal_strain: f64,
    pub pocket_burial: f64,
    pub pocket_confinement: f64,
    #[serde(default)]
    pub e_pi_stacking: f64,
    #[serde(default)]
    pub n_buried_unsat_polar: f64,
    #[serde(default)]
    pub n_distinct_hbond_residues: usize,
    #[serde(default)]
    pub contact_tightness_ratio: f64,
    #[serde(default)]
    pub receptor_unsat_polar_relief: f64,
    #[serde(default)]
    pub cluster_pop_log: f64,
    #[serde(default)]
    pub dual_track_consensus: f64,
    #[serde(default)]
    pub basin_flatness: f64,
    #[serde(default)]
    pub pharmacophore_constellation_score: f64,
}

/// Computes outward-pointing covalent hybridization unit vectors `u_i` for every atom `i`.
pub fn compute_hybridization_vectors(
    coords: &[[f64; 3]],
    bond_pairs: &[[usize; 2]],
) -> Vec<[f64; 3]> {
    let n = coords.len();
    let mut sum_nb = vec![[0.0_f64; 3]; n];
    for &[u, v] in bond_pairs {
        let vec_uv = sub3(coords[v], coords[u]);
        let d = norm3(vec_uv).max(1e-7);
        let unit_uv = scale3(vec_uv, 1.0 / d);
        sum_nb[u] = add3(sum_nb[u], unit_uv);
        sum_nb[v] = sub3(sum_nb[v], unit_uv);
    }

    let mut out = vec![[0.0_f64; 3]; n];
    for i in 0..n {
        let norm_nb = norm3(sum_nb[i]);
        if norm_nb > 5e-2 {
            out[i] = scale3(sum_nb[i], -1.0 / norm_nb);
        }
    }
    out
}

/// Backpropagates gradients `dE / d(u_i)` through `compute_hybridization_vectors` into `atom_grads`.
pub fn backprop_hybridization_vectors(
    coords: &[[f64; 3]],
    bond_pairs: &[[usize; 2]],
    u_vecs: &[[f64; 3]],
    du_grads: &[[f64; 3]],
    atom_grads: &mut [[f64; 3]],
) {
    let n = coords.len();
    let mut sum_nb = vec![[0.0_f64; 3]; n];
    for &[u, v] in bond_pairs {
        let vec_uv = sub3(coords[v], coords[u]);
        let d = norm3(vec_uv).max(1e-7);
        let unit_uv = scale3(vec_uv, 1.0 / d);
        sum_nb[u] = add3(sum_nb[u], unit_uv);
        sum_nb[v] = sub3(sum_nb[v], unit_uv);
    }

    let mut g_sum_nb = vec![[0.0_f64; 3]; n];
    for i in 0..n {
        let norm_nb = norm3(sum_nb[i]);
        if norm_nb > 5e-2 {
            let ui = u_vecs[i];
            let gu = du_grads[i];
            let proj = dot3(gu, ui);
            // u_i = -sum_nb / norm_nb -> ds = -(gu - (gu . u_i) u_i) / norm_nb
            g_sum_nb[i] = scale3(sub3(gu, scale3(ui, proj)), -1.0 / norm_nb);
        }
    }

    for &[u, v] in bond_pairs {
        let vec_uv = sub3(coords[v], coords[u]);
        let d_raw = norm3(vec_uv);
        if d_raw > 1e-7 {
            let unit_uv = scale3(vec_uv, 1.0 / d_raw);
            let g_unit = sub3(g_sum_nb[u], g_sum_nb[v]);
            let proj = dot3(g_unit, unit_uv);
            let g_vec = scale3(sub3(g_unit, scale3(unit_uv, proj)), 1.0 / d_raw);
            atom_grads[u] = sub3(atom_grads[u], g_vec);
            atom_grads[v] = add3(atom_grads[v], g_vec);
        }
    }
}

/// 3D precomputed trilinear potential grid with analytical spatial derivatives.
#[derive(Debug, Clone)]
pub struct TrilinearGrid {
    pub origin: [f64; 3],
    pub box_size: [f64; 3],
    pub dims: [usize; 3], // [nx, ny, nz]
    pub data: Vec<[f64; 5]>, // flattened [iz * (ny * nx) + iy * nx + ix] -> [attr, rep, lipo, hb_don, hb_acc]
}

impl TrilinearGrid {
    pub fn from_receptor(
        receptor: &MoleculeTopology,
        center: [f64; 3],
        box_lengths: f64,
        spacing: f64,
        weights: Option<&ScoringWeights>,
    ) -> Self {
        let default_w = ScoringWeights::trajectory_defaults();
        let w = weights.unwrap_or(&default_w);
        let box_size = [box_lengths, box_lengths, box_lengths];
        let origin = [
            center[0] - 0.5 * box_size[0],
            center[1] - 0.5 * box_size[1],
            center[2] - 0.5 * box_size[2],
        ];
        let nx = (box_size[0] / spacing).ceil() as usize + 1;
        let ny = (box_size[1] / spacing).ceil() as usize + 1;
        let nz = (box_size[2] / spacing).ceil() as usize + 1;

        let dx_step = if nx > 1 { box_size[0] / ((nx - 1) as f64) } else { spacing };
        let dy_step = if ny > 1 { box_size[1] / ((ny - 1) as f64) } else { spacing };
        let dz_step = if nz > 1 { box_size[2] / ((nz - 1) as f64) } else { spacing };

        let n_rec = receptor.num_atoms();
        let is_active_metal: Vec<bool> = (0..n_rec)
            .map(|a| {
                receptor.is_metal[a]
                    && receptor.atomic_numbers[a] != 11
                    && receptor.atomic_numbers[a] != 19
                    && norm3(sub3(receptor.coords_ref[a], center)) <= 10.0
            })
            .collect();
        let coord_metals: Vec<[f64; 3]> = (0..n_rec)
            .filter(|&a| is_active_metal[a])
            .map(|a| receptor.coords_ref[a])
            .collect();

        let mut rec_first_shell = vec![0.0_f64; n_rec];
        let mut rec_metal_env = vec![0.0_f64; n_rec];
        if !coord_metals.is_empty() {
            for a in 0..n_rec {
                if !is_active_metal[a] {
                    let min_d = coord_metals
                        .iter()
                        .map(|&mc| norm3(sub3(receptor.coords_ref[a], mc)))
                        .fold(f64::INFINITY, f64::min);
                    if min_d <= 4.65 {
                        rec_first_shell[a] = 1.0;
                    }
                    if min_d <= 8.50 {
                        rec_metal_env[a] = 1.0;
                    }
                }
            }
        }

        let mut hard_thresh_grid = vec![0.0_f64; n_rec];
        let mut rep_scale_grid = vec![0.0_f64; n_rec];
        for a in 0..n_rec {
            let rm = if is_active_metal[a] { 1.0 } else { 0.0 };
            let rp = if receptor.is_donor[a] || receptor.is_acceptor[a] {
                1.0
            } else {
                0.0
            };
            hard_thresh_grid[a] =
                -0.40 - 0.85 * rm - 0.55 * rec_first_shell[a] - 0.50 * rec_metal_env[a] * rp;
            let factor = (1.0 - 0.88 * rm - 0.55 * rec_first_shell[a] - 0.45 * rec_metal_env[a] * rp)
                .max(0.08);
            rep_scale_grid[a] = w.w_repulsion * factor;
        }

        let probe_vdw = 1.90_f64;
        let metal_scale = if w.w_hbond.abs() > 1e-6 {
            w.w_metal / w.w_hbond
        } else {
            1.78
        };
        let cut_sq = w.cutoff_angstrom * w.cutoff_angstrom;

        match std::env::var("KITE3_GRID_BACKEND").as_deref().unwrap_or("cpu") {
            "cuda" => {
                let rec: Vec<[f64;10]> = (0..n_rec).map(|a| [
                    receptor.coords_ref[a][0],receptor.coords_ref[a][1],receptor.coords_ref[a][2],
                    receptor.vdw_radii[a],hard_thresh_grid[a],rep_scale_grid[a],
                    receptor.is_hydrophobic[a] as u8 as f64,receptor.is_acceptor[a] as u8 as f64,
                    receptor.is_donor[a] as u8 as f64,is_active_metal[a] as u8 as f64,
                ]).collect();
                let data=crate::gpu_grid::build(&rec,origin,[dx_step,dy_step,dz_step],[nx,ny,nz],
                    [w.w_gauss,w.sigma_vinardo,cut_sq,metal_scale],"track2").expect("Required Track2 CUDA receptor grid failed");
                return Self{origin,box_size,dims:[nx,ny,nz],data};
            },
            "cpu" => {},
            other => panic!("Unknown KITE3_GRID_BACKEND: {other}"),
        }

        let slice_len = ny * nx;
        let slices: Vec<Vec<[f64; 5]>> = (0..nz)
            .into_par_iter()
            .map(|iz| {
                let z = origin[2] + (iz as f64) * dz_step;
                let mut slice = vec![[0.0_f64; 5]; slice_len];
                for iy in 0..ny {
                    let y = origin[1] + (iy as f64) * dy_step;
                    for ix in 0..nx {
                        let x = origin[0] + (ix as f64) * dx_step;
                        let pt = [x, y, z];
                        let mut ch_attr = 0.0_f64;
                        let mut ch_rep = 0.0_f64;
                        let mut ch_lipo = 0.0_f64;
                        let mut ch_hb_don = 0.0_f64;
                        let mut ch_hb_acc = 0.0_f64;

                        for a in 0..n_rec {
                            let rc = receptor.coords_ref[a];
                            let dx = pt[0] - rc[0];
                            let dy = pt[1] - rc[1];
                            let dz = pt[2] - rc[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            let dist = d2.sqrt();
                            let r_vdw = receptor.vdw_radii[a];
                            let d_surf = dist - (probe_vdw + r_vdw);

                            let hw = (hard_thresh_grid[a] - d_surf).max(0.0);
                            if hw > 0.0 {
                                ch_rep += 25.0 * hw * hw;
                            }

                            if d2 < cut_sq {
                                let g_arg = d_surf / w.sigma_vinardo;
                                ch_attr += w.w_gauss * (-g_arg * g_arg).reference_exp();

                                if d_surf < 0.0 {
                                    ch_rep += rep_scale_grid[a] * d_surf * d_surf;
                                }

                                if receptor.is_hydrophobic[a] {
                                    let ds_pos = d_surf.max(0.0) / 1.20;
                                    ch_lipo += (-ds_pos * ds_pos).reference_exp();
                                }

                                let hb_arg = (d_surf + 0.35) / 0.45;
                                let hb_rad = (-hb_arg * hb_arg).reference_exp();
                                if receptor.is_acceptor[a] {
                                    ch_hb_don += hb_rad;
                                }
                                if receptor.is_donor[a] {
                                    ch_hb_acc += hb_rad;
                                }
                                if is_active_metal[a] {
                                    let d_surf_polar = dist - (1.70 + r_vdw);
                                    let m_arg = (d_surf_polar + 0.65) / 0.42;
                                    ch_hb_acc += 1.65 * metal_scale * (-m_arg * m_arg).reference_exp();
                                }
                            }
                        }

                        slice[iy * nx + ix] = [ch_attr, ch_rep, ch_lipo, ch_hb_don, ch_hb_acc];
                    }
                }
                slice
            })
            .collect();

        let mut data = Vec::with_capacity(nz * slice_len);
        for s in slices {
            data.extend_from_slice(&s);
        }

        Self {
            origin,
            box_size,
            dims: [nx, ny, nz],
            data,
        }
    }

    #[inline]
    fn idx(&self, iz: usize, iy: usize, ix: usize) -> usize {
        let [nx, ny, _] = self.dims;
        (iz * ny + iy) * nx + ix
    }

    /// Evaluates weighted trilinear grid potential and its analytical spatial gradient at `pt`.
    #[inline]
    pub fn sample_weighted_with_grad(&self, pt: [f64; 3], ch_w: [f64; 5]) -> (f64, [f64; 3]) {
        let [nx, ny, nz] = self.dims;
        let mut u = [0.0_f64; 3];
        let mut du_dx = [0.0_f64; 3];
        let n_arr = [nx, ny, nz];

        for d in 0..3 {
            let span = (n_arr[d].saturating_sub(1)) as f64;
            let raw = (pt[d] - self.origin[d]) / self.box_size[d];
            if raw <= 0.0 {
                u[d] = 0.0;
                du_dx[d] = 0.0;
            } else if raw >= 1.0 {
                u[d] = span;
                du_dx[d] = 0.0;
            } else {
                u[d] = raw * span;
                du_dx[d] = span / self.box_size[d];
            }
        }

        let ix0 = (u[0].floor() as usize).min(nx.saturating_sub(2));
        let iy0 = (u[1].floor() as usize).min(ny.saturating_sub(2));
        let iz0 = (u[2].floor() as usize).min(nz.saturating_sub(2));

        let fx = (u[0] - (ix0 as f64)).clamp(0.0, 1.0);
        let fy = (u[1] - (iy0 as f64)).clamp(0.0, 1.0);
        let fz = (u[2] - (iz0 as f64)).clamp(0.0, 1.0);

        let dot5 = |a: [f64; 5]| -> f64 {
            a[0] * ch_w[0] + a[1] * ch_w[1] + a[2] * ch_w[2] + a[3] * ch_w[3] + a[4] * ch_w[4]
        };

        let c000 = dot5(self.data[self.idx(iz0, iy0, ix0)]);
        let c001 = dot5(self.data[self.idx(iz0, iy0, ix0 + 1)]);
        let c010 = dot5(self.data[self.idx(iz0, iy0 + 1, ix0)]);
        let c011 = dot5(self.data[self.idx(iz0, iy0 + 1, ix0 + 1)]);
        let c100 = dot5(self.data[self.idx(iz0 + 1, iy0, ix0)]);
        let c101 = dot5(self.data[self.idx(iz0 + 1, iy0, ix0 + 1)]);
        let c110 = dot5(self.data[self.idx(iz0 + 1, iy0 + 1, ix0)]);
        let c111 = dot5(self.data[self.idx(iz0 + 1, iy0 + 1, ix0 + 1)]);

        let c00 = (1.0 - fx) * c000 + fx * c001;
        let c01 = (1.0 - fx) * c010 + fx * c011;
        let c10 = (1.0 - fx) * c100 + fx * c101;
        let c11 = (1.0 - fx) * c110 + fx * c111;

        let c0 = (1.0 - fy) * c00 + fy * c01;
        let c1 = (1.0 - fy) * c10 + fy * c11;
        let val = (1.0 - fz) * c0 + fz * c1;

        let dfx = (1.0 - fz) * ((1.0 - fy) * (c001 - c000) + fy * (c011 - c010))
            + fz * ((1.0 - fy) * (c101 - c100) + fy * (c111 - c110));
        let dfy = (1.0 - fz) * (c01 - c00) + fz * (c11 - c10);
        let dfz = c1 - c0;

        (
            val,
            [dfx * du_dx[0], dfy * du_dx[1], dfz * du_dx[2]],
        )
    }
}

const MDN_MEANS: [[f64; 3]; 4] = [
    [2.85, 4.65, 6.10],
    [3.85, 5.20, 6.50],
    [3.75, 4.85, 6.20],
    [2.15, 2.55, 4.20],
];

const MDN_STDS: [[f64; 3]; 4] = [
    [0.28, 0.45, 0.65],
    [0.45, 0.65, 0.80],
    [0.35, 0.50, 0.70],
    [0.22, 0.30, 0.55],
];

const MDN_WEIGHTS: [[f64; 3]; 4] = [
    [0.65, 0.25, 0.10],
    [0.55, 0.30, 0.15],
    [0.50, 0.35, 0.15],
    [0.70, 0.20, 0.10],
];

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).reference_exp())
}

#[derive(Debug, Clone)]
pub struct KITE3ScoringFunction {
    pub receptor: MoleculeTopology,
    pub ligand: MoleculeTopology,
    pub weights: ScoringWeights,
    pub pocket_center: Option<[f64; 3]>,
    pub pocket_radius: f64,
    pub has_metal_site: bool,
    pub is_active_metal: Vec<bool>,
    pub u_rec: Vec<[f64; 3]>,
    pub rec_first_shell: Vec<f64>,
    pub rec_metal_env: Vec<f64>,
    pub torsion_quads: Vec<[usize; 4]>,
    pub torsion_is_sp2: Vec<f64>,
    pub rec_rings: Vec<([f64; 3], [f64; 3])>,
    pub rec_cations: Vec<[f64; 3]>,
    pub lig_cations: Vec<usize>,
    pub rec_pocket_burial_count: Vec<usize>,
    pub num_rec_residues: usize,
    pub rec_apolar_ratio: f64,
    pub walker_basin_coords: Vec<Vec<[f64; 3]>>,
    pub track_lbfgs_coords: Vec<(usize, Vec<[f64; 3]>)>,
}

impl KITE3ScoringFunction {
    pub fn new(
        receptor: MoleculeTopology,
        ligand: MoleculeTopology,
        weights: Option<ScoringWeights>,
        pocket_center: Option<[f64; 3]>,
    ) -> Self {
        let w = weights.unwrap_or_else(|| ScoringWeights::from_calibrated_json(None));
        let n_rec = receptor.num_atoms();
        let u_rec = compute_hybridization_vectors(&receptor.coords_ref, &receptor.bond_pairs);

        let is_active_metal: Vec<bool> = (0..n_rec)
            .map(|a| {
                receptor.is_metal[a]
                    && receptor.atomic_numbers[a] != 11
                    && receptor.atomic_numbers[a] != 19
                    && match pocket_center {
                        Some(pc) => norm3(sub3(receptor.coords_ref[a], pc)) <= 10.0,
                        None => true,
                    }
            })
            .collect();

        let coord_metals: Vec<[f64; 3]> = (0..n_rec)
            .filter(|&a| is_active_metal[a])
            .map(|a| receptor.coords_ref[a])
            .collect();

        let has_metal_site = !coord_metals.is_empty();
        let mut rec_first_shell = vec![0.0_f64; n_rec];
        let mut rec_metal_env = vec![0.0_f64; n_rec];
        if has_metal_site {
            for a in 0..n_rec {
                if !is_active_metal[a] {
                    let min_d = coord_metals
                        .iter()
                        .map(|&mc| norm3(sub3(receptor.coords_ref[a], mc)))
                        .fold(f64::INFINITY, f64::min);
                    if min_d <= 4.65 {
                        rec_first_shell[a] = 1.0;
                    }
                    if min_d <= 8.50 {
                        rec_metal_env[a] = 1.0;
                    }
                }
            }
        }

        let mut rec_rings = Vec::new();
        for ring in &receptor.aromatic_rings {
            if ring.atom_indices.len() >= 3 {
                let inv_m = 1.0 / (ring.atom_indices.len() as f64);
                let mut c = [0.0_f64; 3];
                for &idx in &ring.atom_indices {
                    c = add3(c, receptor.coords_ref[idx]);
                }
                c = scale3(c, inv_m);
                let p0 = receptor.coords_ref[ring.atom_indices[0]];
                let p1 = receptor.coords_ref[ring.atom_indices[1]];
                let p2 = receptor.coords_ref[ring.atom_indices[2]];
                let n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
                let n_len = (dot3(n_raw, n_raw) + 1e-12).sqrt();
                let n_unit = scale3(n_raw, 1.0 / n_len);
                rec_rings.push((c, n_unit));
            }
        }

        let rec_cations: Vec<[f64; 3]> = (0..n_rec)
            .filter(|&a| receptor.is_cationic.get(a).copied().unwrap_or(false))
            .map(|a| receptor.coords_ref[a])
            .collect();

        let lig_cations: Vec<usize> = (0..ligand.num_atoms())
            .filter(|&i| ligand.is_cationic.get(i).copied().unwrap_or(false))
            .collect();

        let mut adj_lig = vec![Vec::new(); ligand.num_atoms()];
        for &[u, v] in &ligand.bond_pairs {
            adj_lig[u].push(v);
            adj_lig[v].push(u);
        }

        let mut torsion_quads = Vec::new();
        let mut torsion_is_sp2 = Vec::new();
        for spec in &ligand.rotatable_bonds {
            let u_piv = spec.pivot_u;
            let v_piv = spec.pivot_v;
            let u_nb = adj_lig[u_piv].iter().copied().find(|&nb| nb != v_piv);
            let v_nb = adj_lig[v_piv].iter().copied().find(|&nb| nb != u_piv);
            if let (Some(a), Some(d)) = (u_nb, v_nb) {
                torsion_quads.push([a, u_piv, v_piv, d]);
                let sp2 = if ligand.is_aromatic[u_piv] || ligand.is_aromatic[v_piv] {
                    1.0
                } else {
                    0.0
                };
                torsion_is_sp2.push(sp2);
            }
        }

        let mut rec_pocket_burial_count = vec![0_usize; n_rec];
        for a in 0..n_rec {
            let xa = receptor.coords_ref[a];
            let mut cnt = 0_usize;
            for b in 0..n_rec {
                if a != b {
                    let d = sub3(xa, receptor.coords_ref[b]);
                    if dot3(d, d) <= 4.5 * 4.5 {
                        cnt += 1;
                    }
                }
            }
            rec_pocket_burial_count[a] = cnt;
        }
        let num_rec_residues = receptor
            .residue_ids
            .iter()
            .copied()
            .max()
            .map(|m| m + 1)
            .unwrap_or(1);

        let mut n_near_rec = 0_usize;
        let mut n_apolar_rec = 0_usize;
        for a in 0..n_rec {
            let in_shell = match pocket_center {
                Some(pc) => norm3(sub3(receptor.coords_ref[a], pc)) <= 8.5,
                None => true,
            };
            if in_shell {
                n_near_rec += 1;
                if !receptor.is_donor[a] && !receptor.is_acceptor[a] && !receptor.is_metal[a] {
                    n_apolar_rec += 1;
                }
            }
        }
        let rec_apolar_ratio = if n_near_rec >= 8 {
            (n_apolar_rec as f64) / (n_near_rec as f64)
        } else if n_rec > 0 {
            let ap_all = (0..n_rec)
                .filter(|&a| {
                    !receptor.is_donor[a] && !receptor.is_acceptor[a] && !receptor.is_metal[a]
                })
                .count();
            (ap_all as f64) / (n_rec as f64)
        } else {
            0.60
        };

        Self {
            receptor,
            ligand,
            weights: w,
            pocket_center,
            pocket_radius: 9.5,
            has_metal_site,
            is_active_metal,
            u_rec,
            rec_first_shell,
            rec_metal_env,
            torsion_quads,
            torsion_is_sp2,
            rec_rings,
            rec_cations,
            lig_cations,
            rec_pocket_burial_count,
            num_rec_residues,
            rec_apolar_ratio,
            walker_basin_coords: Vec::new(),
            track_lbfgs_coords: Vec::new(),
        }
    }

    pub fn compute_pocket_apolar_ratio(&self, center: [f64; 3]) -> f64 {
        let n_rec = self.receptor.num_atoms();
        let mut n_near = 0_usize;
        let mut n_apolar = 0_usize;
        for a in 0..n_rec {
            if norm3(sub3(self.receptor.coords_ref[a], center)) <= 8.5 {
                n_near += 1;
                if !self.receptor.is_donor[a]
                    && !self.receptor.is_acceptor[a]
                    && !self.receptor.is_metal[a]
                {
                    n_apolar += 1;
                }
            }
        }
        if n_near >= 8 {
            (n_apolar as f64) / (n_near as f64)
        } else {
            self.rec_apolar_ratio
        }
    }

    /// Evaluates differentiable directional pi-pi stacking (parallel-displaced and T-shaped)
    /// and cation-pi interactions, optionally accumulating exact analytical gradients wrt `lig_coords`.
    pub fn compute_pi_stacking_with_grad(
        &self,
        lig_coords: &[[f64; 3]],
        w_pi: f64,
        grad_scale: f64,
        mut atom_grads: Option<&mut [[f64; 3]]>,
    ) -> f64 {
        if w_pi == 0.0
            || (self.ligand.aromatic_rings.is_empty() && self.lig_cations.is_empty())
            || (self.rec_rings.is_empty() && self.rec_cations.is_empty())
        {
            return 0.0;
        }

        let mut e_pi = 0.0_f64;
        let eff_grad_w = w_pi * grad_scale;

        // 1. Ligand aromatic rings vs Receptor aromatic rings (pi-pi) and Receptor cations (cation-pi)
        for ring in &self.ligand.aromatic_rings {
            let m = ring.atom_indices.len();
            if m < 3 {
                continue;
            }
            let inv_m = 1.0 / (m as f64);
            let mut c_l = [0.0_f64; 3];
            for &idx in &ring.atom_indices {
                c_l = add3(c_l, lig_coords[idx]);
            }
            c_l = scale3(c_l, inv_m);

            let i0 = ring.atom_indices[0];
            let i1 = ring.atom_indices[1];
            let i2 = ring.atom_indices[2];
            let u_vec = sub3(lig_coords[i1], lig_coords[i0]);
            let v_vec = sub3(lig_coords[i2], lig_coords[i0]);
            let w_vec = cross3(u_vec, v_vec);
            let lw_sq = dot3(w_vec, w_vec) + 1e-12;
            let lw = lw_sq.sqrt();
            let n_l = scale3(w_vec, 1.0 / lw);

            let mut g_cl = [0.0_f64; 3];
            let mut g_nl = [0.0_f64; 3];

            // 1a. Pi-Pi (Parallel-displaced and T-shaped) with receptor rings
            for &(c_r, n_r) in &self.rec_rings {
                let d_vec = sub3(c_l, c_r);
                let d_sq = dot3(d_vec, d_vec) + 1e-10;
                if d_sq >= 6.8 * 6.8 {
                    continue;
                }
                let d = d_sq.sqrt();
                let d_hat = scale3(d_vec, 1.0 / d);

                let s = dot3(n_l, n_r);
                let gamma = (s * s + 1e-8).sqrt();
                let dg_ds = s / gamma;

                let pr = dot3(d_hat, n_r);
                let alpha_r = (pr * pr + 1e-8).sqrt();
                let dar_dpr = pr / alpha_r;

                // Parallel-displaced: d in [3.3, 4.4] (center 3.85, width 0.55), gamma >= 0.70, alpha_r >= 0.55
                let z_par = (d - 3.85) / 0.55;
                let r_par = (-z_par * z_par).reference_exp();
                let g_par = sigmoid((gamma - 0.70) / 0.08);
                let s_par = sigmoid((alpha_r - 0.55) / 0.10);
                let v_par = r_par * g_par * s_par;

                // T-shaped: d in [4.4, 5.5] (center 4.95, width 0.55), gamma <= 0.45
                let z_t = (d - 4.95) / 0.55;
                let r_t = (-z_t * z_t).reference_exp();
                let g_t = sigmoid((0.45 - gamma) / 0.08);
                let v_t = 0.75 * r_t * g_t;

                e_pi += w_pi * (v_par + v_t);

                if atom_grads.is_some() {
                    let dr_par_dd = r_par * (-2.0 * z_par / 0.55);
                    let dg_par_dg = g_par * (1.0 - g_par) / 0.08;
                    let ds_par_dar = s_par * (1.0 - s_par) / 0.10;

                    let dr_t_dd = r_t * (-2.0 * z_t / 0.55);
                    let dg_t_dg = -g_t * (1.0 - g_t) / 0.08;

                    let dv_dd = eff_grad_w * (dr_par_dd * g_par * s_par + 0.75 * dr_t_dd * g_t);
                    let dv_ds =
                        eff_grad_w * (r_par * dg_par_dg * s_par + 0.75 * r_t * dg_t_dg) * dg_ds;
                    let dv_dpr = eff_grad_w * (r_par * g_par * ds_par_dar) * dar_dpr;

                    // Gradient wrt c_l: dv_dd * d_hat + dv_dpr * (n_r - pr * d_hat) / d
                    let g_pr_cl = scale3(sub3(n_r, scale3(d_hat, pr)), dv_dpr / d);
                    g_cl = add3(g_cl, add3(scale3(d_hat, dv_dd), g_pr_cl));

                    // Gradient wrt n_l: dv_ds * n_r
                    g_nl = add3(g_nl, scale3(n_r, dv_ds));
                }
            }

            // 1b. Cation-Pi: Ligand aromatic ring vs Receptor cationic centers
            for &x_cat in &self.rec_cations {
                let d_vec = sub3(c_l, x_cat);
                let d_sq = dot3(d_vec, d_vec) + 1e-10;
                if d_sq >= 6.2 * 6.2 {
                    continue;
                }
                let d = d_sq.sqrt();
                let d_hat = scale3(d_vec, 1.0 / d);

                let p = dot3(d_hat, n_l);
                let alpha = (p * p + 1e-8).sqrt();
                let da_dp = p / alpha;

                let z_cat = (d - 3.95) / 0.65;
                let r_cat = (-z_cat * z_cat).reference_exp();
                let g_cat = sigmoid((alpha - 0.65) / 0.08);
                let v_cat = 1.15 * r_cat * g_cat;

                e_pi += w_pi * v_cat;

                if atom_grads.is_some() {
                    let dr_dd = r_cat * (-2.0 * z_cat / 0.65);
                    let dg_da = g_cat * (1.0 - g_cat) / 0.08;
                    let dv_dd = eff_grad_w * 1.15 * dr_dd * g_cat;
                    let dv_dp = eff_grad_w * 1.15 * r_cat * dg_da * da_dp;

                    let g_p_cl = scale3(sub3(n_l, scale3(d_hat, p)), dv_dp / d);
                    g_cl = add3(g_cl, add3(scale3(d_hat, dv_dd), g_p_cl));
                    g_nl = add3(g_nl, scale3(d_hat, dv_dp));
                }
            }

            if let Some(ref mut grads) = atom_grads {
                let g_cl_atom = scale3(g_cl, inv_m);
                for &idx in &ring.atom_indices {
                    grads[idx] = add3(grads[idx], g_cl_atom);
                }
                let proj_w = dot3(g_nl, n_l);
                let g_w = scale3(sub3(g_nl, scale3(n_l, proj_w)), 1.0 / lw);
                let g_u = cross3(v_vec, g_w);
                let g_v = cross3(g_w, u_vec);
                grads[i0] = sub3(grads[i0], add3(g_u, g_v));
                grads[i1] = add3(grads[i1], g_u);
                grads[i2] = add3(grads[i2], g_v);
            }
        }

        // 2. Cation-Pi: Ligand cationic centers vs Receptor aromatic rings
        for &cat_idx in &self.lig_cations {
            let x_cat = lig_coords[cat_idx];
            for &(c_r, n_r) in &self.rec_rings {
                let d_vec = sub3(x_cat, c_r);
                let d_sq = dot3(d_vec, d_vec) + 1e-10;
                if d_sq >= 6.2 * 6.2 {
                    continue;
                }
                let d = d_sq.sqrt();
                let d_hat = scale3(d_vec, 1.0 / d);

                let p = dot3(d_hat, n_r);
                let alpha = (p * p + 1e-8).sqrt();
                let da_dp = p / alpha;

                let z_cat = (d - 3.95) / 0.65;
                let r_cat = (-z_cat * z_cat).reference_exp();
                let g_cat = sigmoid((alpha - 0.65) / 0.08);
                let v_cat = 1.15 * r_cat * g_cat;

                e_pi += w_pi * v_cat;

                if let Some(ref mut grads) = atom_grads {
                    let dr_dd = r_cat * (-2.0 * z_cat / 0.65);
                    let dg_da = g_cat * (1.0 - g_cat) / 0.08;
                    let dv_dd = eff_grad_w * 1.15 * dr_dd * g_cat;
                    let dv_dp = eff_grad_w * 1.15 * r_cat * dg_da * da_dp;

                    let g_p = scale3(sub3(n_r, scale3(d_hat, p)), dv_dp / d);
                    grads[cat_idx] = add3(grads[cat_idx], add3(scale3(d_hat, dv_dd), g_p));
                }
            }
        }

        e_pi
    }

    /// Computes canonical Chebyshev dihedral prior and optionally accumulates atom gradients.
    pub fn compute_torsion_dihedral_prior_with_grad(
        &self,
        lig_coords: &[[f64; 3]],
        w_torsion_prior: f64,
        mut atom_grads: Option<&mut [[f64; 3]]>,
    ) -> f64 {
        if self.torsion_quads.is_empty() || w_torsion_prior == 0.0 {
            return 0.0;
        }
        let mut e_sum = 0.0_f64;
        for (q_idx, &[a, u, v, d]) in self.torsion_quads.iter().enumerate() {
            let sp2 = self.torsion_is_sp2[q_idx];
            let b1 = sub3(lig_coords[u], lig_coords[a]);
            let b2 = sub3(lig_coords[v], lig_coords[u]);
            let b3 = sub3(lig_coords[d], lig_coords[v]);

            let n1 = cross3(b1, b2);
            let n2 = cross3(b2, b3);
            let l1_sq = dot3(n1, n1) + 1e-7;
            let l2_sq = dot3(n2, n2) + 1e-7;
            let l1 = l1_sq.sqrt();
            let l2 = l2_sq.sqrt();
            let n1_u = scale3(n1, 1.0 / l1);
            let n2_u = scale3(n2, 1.0 / l2);

            let cos_phi = dot3(n1_u, n2_u).clamp(-1.0, 1.0);
            let cos_2phi = 2.0 * cos_phi * cos_phi - 1.0;
            let cos_3phi = 4.0 * cos_phi * cos_phi * cos_phi - 3.0 * cos_phi;

            let v_sp3 = 0.5 * (1.0 + cos_3phi) + 0.15 * (1.0 + cos_phi);
            let v_sp2 = 0.35 * (1.0 - cos_2phi) + 0.25 * (1.0 + cos_3phi);
            let v_bond = (1.0 - sp2) * v_sp3 + sp2 * v_sp2;
            e_sum += w_torsion_prior * v_bond;

            if let Some(ref mut grads) = atom_grads {
                let dv_sp3 = 6.0 * cos_phi * cos_phi - 1.35;
                let dv_sp2 = 3.0 * cos_phi * cos_phi - 1.40 * cos_phi - 0.75;
                let g_c = w_torsion_prior * ((1.0 - sp2) * dv_sp3 + sp2 * dv_sp2);

                let gn1_u = scale3(n2_u, g_c);
                let gn2_u = scale3(n1_u, g_c);

                let gn1 = scale3(
                    sub3(gn1_u, scale3(n1, dot3(gn1_u, n1) / l1_sq)),
                    1.0 / l1,
                );
                let gn2 = scale3(
                    sub3(gn2_u, scale3(n2, dot3(gn2_u, n2) / l2_sq)),
                    1.0 / l2,
                );

                let gb1 = cross3(b2, gn1);
                let gb2 = add3(cross3(gn1, b1), cross3(b3, gn2));
                let gb3 = cross3(gn2, b2);

                grads[a] = sub3(grads[a], gb1);
                grads[u] = add3(grads[u], sub3(gb1, gb2));
                grads[v] = add3(grads[v], sub3(gb2, gb3));
                grads[d] = add3(grads[d], gb3);
            }
        }
        e_sum
    }

    /// Evaluates fast 3D-grid energy + internal strain and optionally returns Cartesian atom forces.
    pub fn evaluate_grid_fast_with_grad(
        &self,
        lig_coords: &[[f64; 3]],
        grid: &TrilinearGrid,
        need_grad: bool,
    ) -> (f64, Vec<[f64; 3]>) {
        crate::optimizer::record_grid_eval(need_grad);
        let n_lig = lig_coords.len();
        let w = &self.weights;
        let rotor_scale = 1.0 + w.w_rot_entropy * (self.ligand.num_torsions() as f64);
        let inv_rotor = 1.0 / rotor_scale;

        let mut atom_grads = if need_grad {
            vec![[0.0_f64; 3]; n_lig]
        } else {
            Vec::new()
        };

        let half_box = [
            0.5 * grid.box_size[0],
            0.5 * grid.box_size[1],
            0.5 * grid.box_size[2],
        ];
        let box_center = [
            grid.origin[0] + half_box[0],
            grid.origin[1] + half_box[1],
            grid.origin[2] + half_box[2],
        ];

        let mut e_inter = 0.0_f64;
        let mut e_box = 0.0_f64;

        for i in 0..n_lig {
            let lipo_w = if self.ligand.is_hydrophobic[i] {
                w.w_hydrophobic * (1.0 + 2.0 * self.ligand.atomic_logp[i].max(0.0))
            } else {
                0.0
            };
            let don_w = if self.ligand.is_donor[i] { w.w_hbond } else { 0.0 };
            let acc_w = if self.ligand.is_acceptor[i] { w.w_hbond } else { 0.0 };
            let ch_w = [
                inv_rotor,
                inv_rotor,
                lipo_w * inv_rotor,
                don_w * inv_rotor,
                acc_w * inv_rotor,
            ];

            let (val, g_grid) = grid.sample_weighted_with_grad(lig_coords[i], ch_w);
            e_inter += val;
            if need_grad {
                atom_grads[i] = add3(atom_grads[i], g_grid);
            }

            for d in 0..3 {
                let diff = lig_coords[i][d] - box_center[d];
                let margin = half_box[d] - 1.0;
                let excess = diff.abs() - margin;
                if excess > 0.0 {
                    e_box += 10.0 * excess * excess;
                    if need_grad {
                        let sign = if diff >= 0.0 { 1.0 } else { -1.0 };
                        atom_grads[i][d] += 20.0 * excess * sign;
                    }
                }
            }
        }

        let mut e_internal = 0.0_f64;
        for &[u, v] in &self.ligand.nonbonded_pairs {
            let diff = sub3(lig_coords[u], lig_coords[v]);
            let d_int = norm3(diff).max(1e-8);
            let r_min = 0.76 * (self.ligand.vdw_radii[u] + self.ligand.vdw_radii[v]);
            let mut de_dd = 0.0_f64;
            if d_int < r_min {
                let pen = r_min - d_int;
                e_internal += w.w_internal_clash * pen * pen;
                de_dd -= 2.0 * w.w_internal_clash * pen;
            }
            if d_int < 2.15 {
                let pen = 2.15 - d_int;
                e_internal += 25.0 * pen * pen;
                de_dd -= 50.0 * pen;
            }
            if self.ligand.topo_dist[u][v] >= 4 {
                let r_bondi_sum = self.ligand.bondi_radii[u] + self.ligand.bondi_radii[v];
                let pb_intra_thresh = 0.735 * r_bondi_sum;
                if d_int < pb_intra_thresh {
                    let pen = pb_intra_thresh - d_int;
                    e_internal += 60.0 * pen * pen;
                    de_dd -= 120.0 * pen;
                }
            }
            if need_grad && de_dd != 0.0 {
                let g_vec = scale3(diff, de_dd / d_int);
                atom_grads[u] = add3(atom_grads[u], g_vec);
                atom_grads[v] = sub3(atom_grads[v], g_vec);
            }
        }

        if w.w_torsion_prior != 0.0 {
            e_internal += self.compute_torsion_dihedral_prior_with_grad(
                lig_coords,
                w.w_torsion_prior,
                if need_grad {
                    Some(&mut atom_grads)
                } else {
                    None
                },
            );
        }

        (e_inter + e_internal + e_box, atom_grads)
    }

    /// Evaluates full pairwise physicochemical and statistical energy breakdown and optionally
    /// returns exact analytical Cartesian atom forces `dE_total / dx_i`.
    pub fn evaluate_detailed_with_grad(
        &self,
        lig_coords: &[[f64; 3]],
        weights_override: Option<&ScoringWeights>,
        pocket_center_override: Option<[f64; 3]>,
        need_grad: bool,
    ) -> (EnergyBreakdown, Vec<[f64; 3]>) {
        crate::optimizer::record_exact_eval();
        let w = weights_override.unwrap_or(&self.weights);
        let n_lig = lig_coords.len();
        let n_rec = self.receptor.num_atoms();
        let rotor_scale = 1.0 + w.w_rot_entropy * (self.ligand.num_torsions() as f64);
        let inv_rotor = 1.0 / rotor_scale;

        let mut atom_grads = if need_grad {
            vec![[0.0_f64; 3]; n_lig]
        } else {
            Vec::new()
        };

        let u_lig = if w.use_directional_hbond {
            compute_hybridization_vectors(lig_coords, &self.ligand.bond_pairs)
        } else {
            Vec::new()
        };
        let mut du_lig_grads = if need_grad && w.use_directional_hbond {
            vec![[0.0_f64; 3]; n_lig]
        } else {
            Vec::new()
        };

        let mut steric_gauss = 0.0_f64;
        let mut steric_rep = 0.0_f64;
        let mut e_hb_total = 0.0_f64;
        let mut e_lipo_encl = 0.0_f64;
        let mut e_desolv = 0.0_f64;
        let mut e_elec = 0.0_f64;
        let mut e_mdn = 0.0_f64;
        let mut e_burial_sum = 0.0_f64;

        let vdw_allow = w.vdw_soft_allowance;
        let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        let sr_scale = w.mdn_short_range_scale;
        let has_sr = (sr_scale - 1.0).abs() >= 1e-6;
        let shell_scale = [sr_scale, 1.0, 0.75];

        // Buffers for Pocket Burial & Contact Density across ligand atoms
        let mut atom_burials = vec![0.0_f64; n_lig];
        let mut cavity_wraps = vec![0.0_f64; n_lig];
        let mut c_opts = vec![0.0_f64; n_lig];
        let mut opt_dir_vecs = vec![[0.0_f64; 3]; n_lig];

        let mut n_tight_contacts = 0_usize;
        let mut n_total_contacts = 0_usize;
        let mut lig_unsat_polar_count = 0.0_f64;
        let mut rec_best_hbond_e = vec![0.0_f64; n_rec];
        let mut rec_lig_nbs_43 = vec![0_usize; n_rec];
        let mut rec_lipo_smother_nbs = vec![0_usize; n_rec];
        let mut rec_min_dsurf = vec![f64::INFINITY; n_rec];
        let mut res_hbond_e = vec![0.0_f64; self.num_rec_residues.max(1)];

        // First pass over ligand atoms i and receptor atoms a
        for i in 0..n_lig {
            let xi = lig_coords[i];
            let r_lig = self.ligand.vdw_radii[i];
            let lig_don = self.ligand.is_donor[i];
            let lig_acc = self.ligand.is_acceptor[i];
            let lig_polar = lig_don || lig_acc;
            let lig_lipo = self.ligand.is_hydrophobic[i];
            let lig_arom_or_lipo = self.ligand.is_aromatic[i] || lig_lipo;
            let lig_metal = self.ligand.is_metal[i];
            let q_lig = self.ligand.partial_charges[i];

            let mut c_lipo_sum = 0.0_f64;
            let mut weighted_lipo_vec = [0.0_f64; 3];
            let mut burial_count = 0.0_f64;
            let mut hb_formed = 0.0_f64;
            let mut rec_nbs_43_i = 0_usize;
            let mut rec_lipo_wall_i = 0_usize;
            let mut best_hbond_e_i = 0.0_f64;
            let mut best_metal_e_i = 0.0_f64;

            for a in 0..n_rec {
                let xa = self.receptor.coords_ref[a];
                let diff = sub3(xi, xa);
                let dist_sq = dot3(diff, diff) + 1e-10;
                let dist = dist_sq.sqrt();
                let r_sum = r_lig + self.receptor.vdw_radii[a];
                let d_surf = dist - r_sum;

                if dist <= 4.3 {
                    rec_nbs_43_i += 1;
                    rec_lig_nbs_43[a] += 1;
                    if self.receptor.is_hydrophobic[a] && d_surf <= 0.55 {
                        rec_lipo_wall_i += 1;
                    }
                }
                if lig_lipo && d_surf <= 0.38 {
                    rec_lipo_smother_nbs[a] += 1;
                }
                if d_surf < rec_min_dsurf[a] {
                    rec_min_dsurf[a] = d_surf;
                }
                if d_surf <= 1.20 {
                    n_total_contacts += 1;
                    if (-0.15..=0.45).contains(&d_surf) {
                        n_tight_contacts += 1;
                    }
                }

                let rec_m = if self.is_active_metal[a] { 1.0 } else { 0.0 };
                let hb_pair = (lig_don && self.receptor.is_acceptor[a])
                    || (lig_acc && self.receptor.is_donor[a]);
                let hb_m = if hb_pair { 1.0 } else { 0.0 };
                let metal_pair = (lig_acc && self.is_active_metal[a])
                    || (lig_metal && self.receptor.is_acceptor[a]);
                let metal_m = if metal_pair { 1.0 } else { 0.0 };

                let hard_base = if vdw_allow > 0.0 { -0.38 } else { -0.40 };
                let hard_thresh = hard_base
                    - 0.45 * metal_m
                    - 0.25 * rec_m
                    - 0.55 * self.rec_metal_env[a] * hb_m
                    - 0.30 * self.rec_first_shell[a];

                if dist >= w.cutoff_angstrom && d_surf >= hard_thresh && dist >= 1.78 {
                    continue;
                }

                let unit_vec = scale3(diff, 1.0 / dist); // (xi - xa) / dist
                let (cut_env, dcut_dr) = if dist >= w.cutoff_angstrom {
                    (0.0, 0.0)
                } else if dist <= w.cutoff_angstrom - 1.5 {
                    (1.0, 0.0)
                } else {
                    ((w.cutoff_angstrom - dist) / 1.5, -1.0 / 1.5)
                };

                let mut de_dr = 0.0_f64;

                // 1. Vinardo Steric Gauss + Repulsion
                let rep_factor = (1.0
                    - 0.50 * metal_m
                    - 0.38 * rec_m
                    - 0.45 * self.rec_metal_env[a] * hb_m
                    - 0.35 * self.rec_first_shell[a])
                    .max(0.08);
                let rep_scale = w.w_repulsion * rep_factor;

                if cut_env > 0.0 {
                    let g_arg = d_surf / w.sigma_vinardo;
                    let g_exp = (-g_arg * g_arg).reference_exp();
                    steric_gauss += w.w_gauss * g_exp * cut_env;
                    if need_grad {
                        let dg_dr = w.w_gauss
                            * g_exp
                            * (dcut_dr - cut_env * 2.0 * g_arg / w.sigma_vinardo);
                        de_dr += dg_dr;
                    }

                    let shift_ds = d_surf + vdw_allow;
                    if shift_ds < 0.0 {
                        let overlap = -shift_ds;
                        steric_rep += rep_scale * overlap * overlap * cut_env;
                        if need_grad {
                            de_dr += rep_scale * (overlap * overlap * dcut_dr - 2.0 * overlap * cut_env);
                        }
                    }
                }

                if d_surf < hard_thresh {
                    let pen = hard_thresh - d_surf;
                    steric_rep += 25.0 * pen * pen;
                    if need_grad {
                        de_dr -= 50.0 * pen;
                    }
                }
                if vdw_allow <= 0.02 && !lig_metal && !self.receptor.is_metal[a] {
                    let r_bondi_sum = self.ligand.bondi_radii[i] + self.receptor.bondi_radii[a];
                    let pb_thresh = 0.76 * r_bondi_sum;
                    if dist < pb_thresh {
                        let pen_pb = pb_thresh - dist;
                        steric_rep += 80.0 * pen_pb * pen_pb;
                        if need_grad {
                            de_dr -= 160.0 * pen_pb;
                        }
                    }
                }
                if vdw_allow > 0.0 && dist < 1.78 {
                    let pen = 1.78 - dist;
                    steric_rep += 200.0 * pen * pen;
                    if need_grad {
                        de_dr -= 400.0 * pen;
                    }
                }

                if cut_env <= 0.0 {
                    if need_grad && de_dr != 0.0 {
                        atom_grads[i] = add3(atom_grads[i], scale3(unit_vec, de_dr * inv_rotor));
                    }
                    continue;
                }

                // 2. Directional H-Bond & Metal Coordination
                let hb_arg = (d_surf + 0.35) / 0.45;
                let hb_exp = (-hb_arg * hb_arg).reference_exp();
                let hb_well = hb_exp * cut_env;
                let dhb_well_dr = hb_exp * (dcut_dr - cut_env * 2.0 * hb_arg / 0.45);

                let m_arg = (d_surf + 0.65) / 0.35;
                let m_exp = (-m_arg * m_arg).reference_exp();
                let metal_well = m_exp * cut_env;
                let dmetal_well_dr = m_exp * (dcut_dr - cut_env * 2.0 * m_arg / 0.35);

                if metal_pair {
                    let e_m_pair = w.w_metal * metal_well;
                    e_hb_total += e_m_pair;
                    if e_m_pair < best_metal_e_i {
                        best_metal_e_i = e_m_pair;
                    }
                    let res_idx = self.receptor.residue_ids.get(a).copied().unwrap_or(0);
                    if res_idx < res_hbond_e.len() {
                        res_hbond_e[res_idx] += e_m_pair;
                    }
                    if need_grad {
                        de_dr += w.w_metal * dmetal_well_dr;
                    }
                }

                if hb_pair {
                    let e_hb_pair = if w.use_directional_hbond {
                        let r_hat_ia = scale3(unit_vec, -1.0); // (xa - xi) / dist
                        let ui = u_lig[i];
                        let ua = self.u_rec[a];
                        let cos_lig = dot3(ui, r_hat_ia);
                        let cos_rec = dot3(ua, unit_vec);
                        let cl_pos = cos_lig.max(0.0);
                        let cr_pos = cos_rec.max(0.0);
                        let ang_lig = 0.25 + 0.75 * cl_pos * cl_pos;
                        let ang_rec = 0.25 + 0.75 * cr_pos * cr_pos;
                        let angular_gate = ang_lig * ang_rec;

                        let e_pair = w.w_hbond * hb_well * angular_gate;
                        e_hb_total += e_pair;

                        if need_grad {
                            de_dr += w.w_hbond * dhb_well_dr * angular_gate;
                            let common = w.w_hbond * hb_well * inv_rotor;
                            let dang_dcl = if cos_lig > 0.0 {
                                1.5 * cos_lig * ang_rec
                            } else {
                                0.0
                            };
                            let dang_dcr = if cos_rec > 0.0 {
                                1.5 * cos_rec * ang_lig
                            } else {
                                0.0
                            };

                            // Gradient wrt u_lig[i]: common * dang_dcl * r_hat_ia
                            if dang_dcl != 0.0 {
                                du_lig_grads[i] = add3(
                                    du_lig_grads[i],
                                    scale3(r_hat_ia, common * dang_dcl),
                                );
                            }
                            // Gradient wrt unit_vec = (xi - xa)/dist:
                            // cos_lig = -ui . unit_vec, cos_rec = ua . unit_vec
                            let g_uvec = sub3(
                                scale3(ua, common * dang_dcr),
                                scale3(ui, common * dang_dcl),
                            );
                            let proj = dot3(g_uvec, unit_vec);
                            let g_xi_ang = scale3(sub3(g_uvec, scale3(unit_vec, proj)), 1.0 / dist);
                            atom_grads[i] = add3(atom_grads[i], g_xi_ang);
                        }
                        e_pair
                    } else {
                        let e_pair = w.w_hbond * hb_well;
                        e_hb_total += e_pair;
                        if need_grad {
                            de_dr += w.w_hbond * dhb_well_dr;
                        }
                        e_pair
                    };

                    if e_hb_pair < best_hbond_e_i {
                        best_hbond_e_i = e_hb_pair;
                    }
                    if e_hb_pair < rec_best_hbond_e[a] {
                        rec_best_hbond_e[a] = e_hb_pair;
                    }
                    let res_idx = self.receptor.residue_ids.get(a).copied().unwrap_or(0);
                    if res_idx < res_hbond_e.len() {
                        res_hbond_e[res_idx] += e_hb_pair;
                    }
                }

                // 3. Accumulate Lipophilic Enclosure sums
                let lipo_pair = lig_lipo && self.receptor.is_hydrophobic[a];
                if lipo_pair {
                    let ds_pos = d_surf.max(0.0) / 1.25;
                    let c_lipo = (-ds_pos * ds_pos).reference_exp() * cut_env;
                    c_lipo_sum += c_lipo;
                    weighted_lipo_vec = add3(weighted_lipo_vec, scale3(unit_vec, c_lipo));
                }

                // 4. Accumulate Polar Burial Desolvation sums
                if lig_polar {
                    let b_arg = d_surf.max(0.0) / 1.50;
                    burial_count += (-b_arg * b_arg).reference_exp() * cut_env;
                    hb_formed += hb_well * hb_m + metal_well * metal_m;
                }

                // 5. Screened Electrostatics
                let q_prod = q_lig * self.receptor.partial_charges[a];
                if q_prod != 0.0 {
                    let denom = dist_sq + 4.0;
                    let e_el = w.w_electrostatic * q_prod / denom;
                    e_elec += e_el * cut_env;
                    if need_grad {
                        let del_dr = e_el * (dcut_dr - cut_env * 2.0 * dist / denom);
                        de_dr += del_dr;
                    }
                }

                // 6. MDN Statistical Potential
                if w.w_mdn > 0.0 {
                    let arom_pair =
                        lig_arom_or_lipo && (self.receptor.is_aromatic[a] || self.receptor.is_hydrophobic[a]);
                    let class_active = [hb_pair, lipo_pair, arom_pair, metal_pair];
                    if class_active.iter().any(|&b| b) {
                        let s1 = sigmoid((d_surf + 0.35) / 0.15);
                        let s2 = sigmoid((1.00 - d_surf) / 0.25);
                        let sr_win = s1 * s2;
                        let (sr_env, dsr_env_dr) = if has_sr {
                            let dsw = s1 * (1.0 - s1) / 0.15 * s2 - s1 * s2 * (1.0 - s2) / 0.25;
                            (
                                1.0 + 0.35 * (sr_scale - 1.0) * sr_win,
                                0.35 * (sr_scale - 1.0) * dsw,
                            )
                        } else {
                            (1.0, 0.0)
                        };

                        let mut pmf_sum = 0.0_f64;
                        let mut dpmf_dr = 0.0_f64;
                        for c_idx in 0..4 {
                            if !class_active[c_idx] {
                                continue;
                            }
                            let mut prob_c = 0.0_f64;
                            let mut dprob_dr = 0.0_f64;
                            for k in 0..3 {
                                let mu = MDN_MEANS[c_idx][k];
                                let sig = MDN_STDS[c_idx][k];
                                let pi = MDN_WEIGHTS[c_idx][k];
                                let sc = if has_sr { shell_scale[k] } else { 1.0 };
                                let z = (dist - mu) / sig;
                                let g = (pi * sc * inv_sqrt_2pi / sig) * (-0.5 * z * z).reference_exp();
                                prob_c += g;
                                dprob_dr += g * (-z / sig);
                            }
                            let p_ref = 0.08_f64;
                            let pmf_c = -(1.0 + prob_c / p_ref).reference_ln();
                            pmf_sum += pmf_c;
                            dpmf_dr += -dprob_dr / (p_ref + prob_c);
                        }

                        e_mdn += w.w_mdn * pmf_sum * sr_env * cut_env;
                        if need_grad {
                            de_dr += w.w_mdn
                                * (dpmf_dr * sr_env * cut_env
                                    + pmf_sum * dsr_env_dr * cut_env
                                    + pmf_sum * sr_env * dcut_dr);
                        }
                    }
                }

                // 7. Accumulate Pocket Burial & Contact Density sums
                let s1_b = sigmoid((d_surf + 0.35) / 0.15);
                let s2_b = sigmoid((1.00 - d_surf) / 0.25);
                let opt_win = s1_b * s2_b * cut_env;
                c_opts[i] += opt_win;
                opt_dir_vecs[i] = add3(opt_dir_vecs[i], scale3(unit_vec, opt_win));

                if need_grad && de_dr != 0.0 {
                    atom_grads[i] = add3(atom_grads[i], scale3(unit_vec, de_dr * inv_rotor));
                }
            }

            // Finalize Term 3 (Lipophilic + Bilateral Enclosure) and Term 4 (Polar Desolvation) for atom i
            let mut dlipo_dc = 0.0_f64;
            let mut dlipo_dw = [0.0_f64; 3];
            if lig_lipo && c_lipo_sum > 0.0 {
                let w_norm = norm3(weighted_lipo_vec);
                let denom = c_lipo_sum + 1e-4;
                let mean_dir_norm = w_norm / denom;
                let clamped_one_minus = (1.0 - mean_dir_norm).clamp(0.0, 1.0);
                let tanh_c = (c_lipo_sum / 3.0).reference_tanh();
                let bilateral_idx = clamped_one_minus * tanh_c;
                let pref = w.w_hydrophobic * (1.0 + 2.0 * self.ligand.atomic_logp[i].max(0.0));
                let factor = 1.0 + w.beta_enclosure * bilateral_idx;
                e_lipo_encl += pref * c_lipo_sum * factor;

                if need_grad {
                    let sech2 = 1.0 - tanh_c * tanh_c;
                    let dbil_dmean = if mean_dir_norm > 0.0 && mean_dir_norm < 1.0 {
                        -tanh_c
                    } else {
                        0.0
                    };
                    let dmean_dc = -w_norm / (denom * denom);
                    let dbil_dc = clamped_one_minus * sech2 / 3.0 + dbil_dmean * dmean_dc;
                    dlipo_dc = pref * (factor + c_lipo_sum * w.beta_enclosure * dbil_dc);
                    if w_norm > 1e-9 && dbil_dmean != 0.0 {
                        let scale_w =
                            pref * c_lipo_sum * w.beta_enclosure * dbil_dmean / (denom * w_norm);
                        dlipo_dw = scale3(weighted_lipo_vec, scale_w);
                    }
                }
            }

            let mut ddesolv_dbur = 0.0_f64;
            let mut ddesolv_dhb = 0.0_f64;
            if lig_polar {
                if rec_nbs_43_i >= 7
                    && rec_lipo_wall_i >= 3
                    && best_hbond_e_i > -0.22
                    && best_metal_e_i > -0.28
                {
                    let pol_w = if lig_don || q_lig.abs() >= 0.25 {
                        1.0
                    } else {
                        0.45
                    };
                    let wall_scale = ((rec_lipo_wall_i - 2) as f64 / 3.0).clamp(0.35, 1.25);
                    lig_unsat_polar_count += pol_w * wall_scale;
                }
                let uncomp = burial_count * 0.15 - 2.5 * hb_formed;
                if uncomp > 0.0 {
                    e_desolv += w.w_polar_desolv * uncomp;
                    if need_grad {
                        ddesolv_dbur = w.w_polar_desolv * 0.15;
                        ddesolv_dhb = -w.w_polar_desolv * 2.5;
                    }
                }
            }

            // Compute Pocket Burial scalars for atom i
            let c_opt = c_opts[i];
            let ab = (c_opt / 3.5).reference_tanh();
            let o_norm = norm3(opt_dir_vecs[i]);
            let o_denom = c_opt + 1e-4;
            let opt_dir_norm = o_norm / o_denom;
            let cw = (1.0 - opt_dir_norm).clamp(0.0, 1.0) * ab;
            atom_burials[i] = ab;
            cavity_wraps[i] = cw;
            e_burial_sum += ab * (1.0 + 1.5 * cw);

            // Second pass over receptor atoms a for atom i to backprop coupled sums (Term 3 & Term 4)
            if need_grad && (dlipo_dc != 0.0 || ddesolv_dbur != 0.0) {
                for a in 0..n_rec {
                    let xa = self.receptor.coords_ref[a];
                    let diff = sub3(xi, xa);
                    let dist_sq = dot3(diff, diff) + 1e-10;
                    if dist_sq >= w.cutoff_angstrom * w.cutoff_angstrom {
                        continue;
                    }
                    let dist = dist_sq.sqrt();
                    let unit_vec = scale3(diff, 1.0 / dist);
                    let d_surf = dist - (r_lig + self.receptor.vdw_radii[a]);
                    let (cut_env, dcut_dr) = if dist <= w.cutoff_angstrom - 1.5 {
                        (1.0, 0.0)
                    } else {
                        ((w.cutoff_angstrom - dist) / 1.5, -1.0 / 1.5)
                    };

                    let mut de_dr_2 = 0.0_f64;
                    if dlipo_dc != 0.0 && self.receptor.is_hydrophobic[a] {
                        let ds_pos = d_surf.max(0.0) / 1.25;
                        let l_exp = (-ds_pos * ds_pos).reference_exp();
                        let c_lipo = l_exp * cut_env;
                        let dclipo_dr = if d_surf > 0.0 {
                            l_exp * (dcut_dr - cut_env * 2.0 * ds_pos / 1.25)
                        } else {
                            l_exp * dcut_dr
                        };
                        de_dr_2 += (dlipo_dc + dot3(dlipo_dw, unit_vec)) * dclipo_dr;
                        if c_lipo > 0.0 {
                            let proj = dot3(dlipo_dw, unit_vec);
                            let g_u = scale3(
                                sub3(dlipo_dw, scale3(unit_vec, proj)),
                                c_lipo * inv_rotor / dist,
                            );
                            atom_grads[i] = add3(atom_grads[i], g_u);
                        }
                    }

                    if ddesolv_dbur != 0.0 {
                        let b_pos = d_surf.max(0.0) / 1.50;
                        let b_exp = (-b_pos * b_pos).reference_exp();
                        let dbur_dr = if d_surf > 0.0 {
                            b_exp * (dcut_dr - cut_env * 2.0 * b_pos / 1.50)
                        } else {
                            b_exp * dcut_dr
                        };
                        de_dr_2 += ddesolv_dbur * dbur_dr;

                        let hb_pair = (lig_don && self.receptor.is_acceptor[a])
                            || (lig_acc && self.receptor.is_donor[a]);
                        if hb_pair {
                            let hb_arg = (d_surf + 0.35) / 0.45;
                            let hb_exp = (-hb_arg * hb_arg).reference_exp();
                            let dhb_dr = hb_exp * (dcut_dr - cut_env * 2.0 * hb_arg / 0.45);
                            de_dr_2 += ddesolv_dhb * dhb_dr;
                        }
                        let metal_pair = (lig_acc && self.is_active_metal[a])
                            || (lig_metal && self.receptor.is_acceptor[a]);
                        if metal_pair {
                            let m_arg = (d_surf + 0.65) / 0.35;
                            let m_exp = (-m_arg * m_arg).reference_exp();
                            let dm_dr = m_exp * (dcut_dr - cut_env * 2.0 * m_arg / 0.35);
                            de_dr_2 += ddesolv_dhb * dm_dr;
                        }
                    }

                    if de_dr_2 != 0.0 {
                        atom_grads[i] = add3(atom_grads[i], scale3(unit_vec, de_dr_2 * inv_rotor));
                    }
                }
            }
        }

        // Complete Term 7 (Pocket Burial & Contact Density)
        let n_lig_f = (n_lig.max(1)) as f64;
        let contact_ratio = atom_burials.iter().sum::<f64>() / n_lig_f;
        let burial_score = e_burial_sum + 0.75 * n_lig_f * contact_ratio * contact_ratio;
        let e_burial = w.w_pocket_burial * burial_score;

        if need_grad && w.include_burial_in_total && w.w_pocket_burial != 0.0 {
            for i in 0..n_lig {
                let c_opt = c_opts[i];
                if c_opt <= 0.0 {
                    continue;
                }
                let ab = atom_burials[i];
                let cw = cavity_wraps[i];
                let sech2 = 1.0 - ab * ab;
                let dab_dc = sech2 / 3.5;

                let o_vec = opt_dir_vecs[i];
                let o_norm = norm3(o_vec);
                let o_denom = c_opt + 1e-4;
                let opt_dir_norm = o_norm / o_denom;
                let clamped_om = (1.0 - opt_dir_norm).clamp(0.0, 1.0);

                let d_bs_dab = 1.0 + 1.5 * cw + 1.5 * ab * clamped_om + 1.5 * contact_ratio;
                let d_cw_dnorm = if opt_dir_norm > 0.0 && opt_dir_norm < 1.0 {
                    -ab
                } else {
                    0.0
                };
                let dnorm_dc = -o_norm / (o_denom * o_denom);
                let dbur_dc = w.w_pocket_burial * (d_bs_dab * dab_dc + 1.5 * ab * d_cw_dnorm * dnorm_dc);
                let dbur_do = if o_norm > 1e-9 && d_cw_dnorm != 0.0 {
                    scale3(
                        o_vec,
                        w.w_pocket_burial * 1.5 * ab * d_cw_dnorm / (o_denom * o_norm),
                    )
                } else {
                    [0.0; 3]
                };

                let xi = lig_coords[i];
                let r_lig = self.ligand.vdw_radii[i];
                for a in 0..n_rec {
                    let xa = self.receptor.coords_ref[a];
                    let diff = sub3(xi, xa);
                    let dist_sq = dot3(diff, diff) + 1e-10;
                    if dist_sq >= w.cutoff_angstrom * w.cutoff_angstrom {
                        continue;
                    }
                    let dist = dist_sq.sqrt();
                    let unit_vec = scale3(diff, 1.0 / dist);
                    let d_surf = dist - (r_lig + self.receptor.vdw_radii[a]);
                    let (cut_env, dcut_dr) = if dist <= w.cutoff_angstrom - 1.5 {
                        (1.0, 0.0)
                    } else {
                        ((w.cutoff_angstrom - dist) / 1.5, -1.0 / 1.5)
                    };
                    let s1 = sigmoid((d_surf + 0.35) / 0.15);
                    let s2 = sigmoid((1.00 - d_surf) / 0.25);
                    let opt_win = s1 * s2 * cut_env;
                    let dopt_dr = (s1 * (1.0 - s1) / 0.15 * s2 - s1 * s2 * (1.0 - s2) / 0.25) * cut_env
                        + s1 * s2 * dcut_dr;

                    let de_dr_b = (dbur_dc + dot3(dbur_do, unit_vec)) * dopt_dr;
                    atom_grads[i] = add3(atom_grads[i], scale3(unit_vec, de_dr_b * inv_rotor));
                    if opt_win > 0.0 {
                        let proj = dot3(dbur_do, unit_vec);
                        let g_u = scale3(
                            sub3(dbur_do, scale3(unit_vec, proj)),
                            opt_win * inv_rotor / dist,
                        );
                        atom_grads[i] = add3(atom_grads[i], g_u);
                    }
                }
            }
        }

        if need_grad && w.use_directional_hbond {
            backprop_hybridization_vectors(
                lig_coords,
                &self.ligand.bond_pairs,
                &u_lig,
                &du_lig_grads,
                &mut atom_grads,
            );
        }

        // 7b. Directional Pi-Pi Stacking & Cation-Pi Potential
        let e_pi_stacking = self.compute_pi_stacking_with_grad(
            lig_coords,
            w.w_pi_stacking,
            inv_rotor,
            if need_grad {
                Some(&mut atom_grads)
            } else {
                None
            },
        );

        // 8. Internal 1-4+ Ligand Steric Clash Penalty + Canonical Dihedral Prior
        let mut e_internal = 0.0_f64;
        for &[u, v] in &self.ligand.nonbonded_pairs {
            let diff = sub3(lig_coords[u], lig_coords[v]);
            let d_int = norm3(diff).max(1e-8);
            let r_min = 0.76 * (self.ligand.vdw_radii[u] + self.ligand.vdw_radii[v]);
            let mut de_dd = 0.0_f64;
            if d_int < r_min {
                let pen = r_min - d_int;
                e_internal += w.w_internal_clash * pen * pen;
                de_dd -= 2.0 * w.w_internal_clash * pen;
            }
            if d_int < 2.15 {
                let pen = 2.15 - d_int;
                e_internal += 25.0 * pen * pen;
                de_dd -= 50.0 * pen;
            }
            if self.ligand.topo_dist[u][v] >= 4 {
                let r_bondi_sum = self.ligand.bondi_radii[u] + self.ligand.bondi_radii[v];
                let pb_intra_thresh = 0.735 * r_bondi_sum;
                if d_int < pb_intra_thresh {
                    let pen = pb_intra_thresh - d_int;
                    e_internal += 60.0 * pen * pen;
                    de_dd -= 120.0 * pen;
                }
            }
            if need_grad && de_dd != 0.0 {
                let g_vec = scale3(diff, de_dd / d_int);
                atom_grads[u] = add3(atom_grads[u], g_vec);
                atom_grads[v] = sub3(atom_grads[v], g_vec);
            }
        }

        if w.w_torsion_prior != 0.0 {
            e_internal += self.compute_torsion_dihedral_prior_with_grad(
                lig_coords,
                w.w_torsion_prior,
                if need_grad {
                    Some(&mut atom_grads)
                } else {
                    None
                },
            );
        }

        // Flat-bottom cavity restraint (zero penalty within 4.0 A of cavity center)
        let mut e_confinement = 0.0_f64;
        let active_center = pocket_center_override.or(self.pocket_center);
        if let Some(center) = active_center {
            if w.pocket_center_confinement > 0.0 && n_lig > 0 {
                let inv_n = 1.0 / (n_lig as f64);
                let mut pose_c = [0.0_f64; 3];
                for &p in lig_coords {
                    pose_c = add3(pose_c, p);
                }
                pose_c = scale3(pose_c, inv_n);
                let diff_c = sub3(pose_c, center);
                let dist_c = norm3(diff_c);
                let r_flat = 4.0_f64;
                let r_wall = (self.pocket_radius - 2.0).max(5.5);
                if dist_c > r_flat {
                    let k_soft = w.pocket_center_confinement.min(0.10);
                    let excess = dist_c - r_flat;
                    e_confinement += k_soft * excess * excess;
                    let mut de_dcom = 2.0 * k_soft * excess;
                    if dist_c > r_wall {
                        let wall_ex = dist_c - r_wall;
                        e_confinement += 2.0 * wall_ex * wall_ex;
                        de_dcom += 4.0 * wall_ex;
                    }
                    if need_grad {
                        let g_c = scale3(diff_c, de_dcom * inv_n / dist_c.max(1e-8));
                        for g in &mut atom_grads {
                            *g = add3(*g, g_c);
                        }
                    }
                }
            }
        }

        let inter_total = steric_gauss
            + steric_rep
            + e_hb_total
            + e_lipo_encl
            + e_desolv
            + e_elec
            + e_mdn
            + e_pi_stacking
            + if w.include_burial_in_total {
                e_burial
            } else {
                0.0
            };
        let total = inter_total * inv_rotor + e_internal + e_confinement;

        let mut rec_unsat_polar_count = 0.0_f64;
        let mut receptor_unsat_polar_relief = 0.0_f64;
        for a in 0..n_rec {
            let rec_polar = (self.receptor.is_donor[a] || self.receptor.is_acceptor[a])
                && !self.is_active_metal[a]
                && self.rec_first_shell[a] == 0.0;
            if !rec_polar {
                continue;
            }
            let is_pol_sc = self
                .receptor
                .is_polar_sidechain
                .get(a)
                .copied()
                .unwrap_or(false);
            let total_env_a = self.rec_pocket_burial_count[a] + rec_lig_nbs_43[a];
            if is_pol_sc
                && self.rec_pocket_burial_count[a] <= 6
                && rec_lipo_smother_nbs[a] >= 2
                && rec_min_dsurf[a] <= 0.20
                && rec_best_hbond_e[a] > -0.20
            {
                rec_unsat_polar_count += 0.65;
            } else if total_env_a >= 6 && rec_best_hbond_e[a] <= -0.25 {
                let depth_w = ((total_env_a as f64) / 8.0).clamp(0.5, 1.5);
                let sc_w = if is_pol_sc { 1.25 } else { 1.0 };
                receptor_unsat_polar_relief += depth_w * sc_w * (-rec_best_hbond_e[a]).min(1.5);
            }
        }
        let n_buried_unsat_polar = lig_unsat_polar_count + rec_unsat_polar_count;
        let n_distinct_hbond_residues = res_hbond_e.iter().filter(|&&e| e <= -0.35).count();
        let contact_tightness_ratio = if n_total_contacts > 0 {
            (n_tight_contacts as f64) / (n_total_contacts as f64)
        } else {
            0.0
        };

        (
            EnergyBreakdown {
                total,
                steric_gauss,
                steric_repulsion: steric_rep,
                hbond: e_hb_total,
                hydrophobic_enclosure: e_lipo_encl,
                polar_desolvation: e_desolv,
                electrostatic: e_elec,
                mdn_statistical: e_mdn,
                internal_strain: e_internal,
                pocket_burial: e_burial,
                pocket_confinement: e_confinement,
                e_pi_stacking,
                n_buried_unsat_polar,
                n_distinct_hbond_residues,
                contact_tightness_ratio,
                receptor_unsat_polar_relief,
                cluster_pop_log: 0.0,
                dual_track_consensus: 0.0,
                basin_flatness: 0.0,
                pharmacophore_constellation_score: 0.0,
            },
            atom_grads,
        )
    }

    /// Computes configurational basin entropy (`ln(1 + N_cluster)` within `1.85 A` RMSD)
    /// and dual-track trajectory consensus for `lig_coords`.
    pub fn compute_basin_entropy_features(&self, lig_coords: &[[f64; 3]]) -> (f64, f64) {
        let n_atoms = lig_coords.len();
        if n_atoms == 0 {
            return (0.0, 0.0);
        }
        let inv_n = 1.0 / (n_atoms as f64);

        let mut n_cluster = 0.0_f64;
        for w_coords in &self.walker_basin_coords {
            if w_coords.len() != n_atoms {
                continue;
            }
            let sum_sq: f64 = lig_coords
                .iter()
                .zip(w_coords.iter())
                .map(|(&a, &b)| {
                    let d = sub3(a, b);
                    dot3(d, d)
                })
                .sum();
            let rmsd = (sum_sq * inv_n).sqrt();
            if rmsd <= 1.85 {
                let u = rmsd / 1.85;
                n_cluster += 1.0 - 0.5 * u * u;
            }
        }
        let cluster_pop_log = (1.0 + n_cluster).reference_ln();

        let mut min_rmsd_a = f64::INFINITY;
        let mut min_rmsd_b = f64::INFINITY;
        let mut min_rmsd_g = f64::INFINITY;
        let mut min_rmsd_rb = f64::INFINITY;
        let mut lbfgs_ab_cnt = 0.0_f64;
        for (track_id, t_coords) in &self.track_lbfgs_coords {
            if t_coords.len() != n_atoms {
                continue;
            }
            let sum_sq: f64 = lig_coords
                .iter()
                .zip(t_coords.iter())
                .map(|(&a, &b)| {
                    let d = sub3(a, b);
                    dot3(d, d)
                })
                .sum();
            let rmsd = (sum_sq * inv_n).sqrt();
            match *track_id {
                0 => {
                    if rmsd < min_rmsd_a {
                        min_rmsd_a = rmsd;
                    }
                    if rmsd <= 1.65 {
                        lbfgs_ab_cnt += 1.0;
                    } else if rmsd < 2.05 {
                        lbfgs_ab_cnt += 0.5 * (2.05 - rmsd) / 0.40;
                    }
                }
                1 => {
                    if rmsd < min_rmsd_b {
                        min_rmsd_b = rmsd;
                    }
                    if rmsd <= 1.65 {
                        lbfgs_ab_cnt += 1.0;
                    } else if rmsd < 2.05 {
                        lbfgs_ab_cnt += 0.5 * (2.05 - rmsd) / 0.40;
                    }
                }
                2 => {
                    if rmsd < min_rmsd_g {
                        min_rmsd_g = rmsd;
                    }
                }
                3 => {
                    if rmsd < min_rmsd_rb {
                        min_rmsd_rb = rmsd;
                    }
                }
                _ => {}
            }
        }

        let mut consensus = 0.0_f64;
        if min_rmsd_a <= 1.65 && min_rmsd_b <= 1.65 {
            let max_ab = min_rmsd_a.max(min_rmsd_b);
            consensus += 1.0 + 0.5 * ((1.65 - max_ab) / 1.65).clamp(0.0, 1.0);
        }
        if lbfgs_ab_cnt > 1.0 {
            consensus += 0.30 * (lbfgs_ab_cnt - 1.0).min(3.0);
        }
        if min_rmsd_rb < 0.10
            && min_rmsd_a.min(min_rmsd_b).min(min_rmsd_g) > 0.10
            && !(min_rmsd_a <= 1.25 && min_rmsd_b <= 1.25)
        {
            consensus = -1.50;
        }

        (cluster_pop_log, consensus)
    }

    /// Computes local basin stability / perturbation flatness (`\Delta E_pert`) across
    /// 6 rigid-body translations (`\pm 0.25 A` along `x, y, z`).
    pub fn compute_basin_flatness(
        &self,
        lig_coords: &[[f64; 3]],
        weights_override: Option<&ScoringWeights>,
        pocket_center_override: Option<[f64; 3]>,
        base_total_e: f64,
    ) -> f64 {
        if lig_coords.is_empty() {
            return 0.0;
        }
        let shifts: [[f64; 3]; 6] = [
            [0.25, 0.0, 0.0],
            [-0.25, 0.0, 0.0],
            [0.0, 0.25, 0.0],
            [0.0, -0.25, 0.0],
            [0.0, 0.0, 0.25],
            [0.0, 0.0, -0.25],
        ];
        let mut pert_coords = vec![[0.0_f64; 3]; lig_coords.len()];
        let mut sum_delta = 0.0_f64;
        for sh in &shifts {
            for (dst, &src) in pert_coords.iter_mut().zip(lig_coords.iter()) {
                *dst = add3(src, *sh);
            }
            let e_pert = self
                .evaluate_detailed_with_grad(
                    &pert_coords,
                    weights_override,
                    pocket_center_override,
                    false,
                )
                .0
                .total;
            let delta = (e_pert - base_total_e).max(0.0).min(25.0);
            sum_delta += delta;
        }
        (sum_delta / 6.0) / 10.0
    }

    /// Computes the maximum-weight 1-to-1 bipartite pharmacophore constellation match score
    /// between distinct ligand pharmacophore atoms/groups (H-bond donors, acceptors, anionic
    /// chelators, aromatic ring centroids, hydrophobic groups) and distinct receptor hotspots
    /// within `1.6 A` that satisfy pairwise distance-triangle consistency (`|d_lig - d_hs| <= 1.2 A`).
    pub fn compute_pharmacophore_constellation_score(
        &self,
        lig_coords: &[[f64; 3]],
        hotspots: &[PocketHotspot],
    ) -> f64 {
        let n_lig = lig_coords.len().min(self.ligand.num_atoms());
        if n_lig == 0 || hotspots.is_empty() {
            return 0.0;
        }

        #[derive(Clone, Copy)]
        struct LigPharmNode {
            coord: [f64; 3],
            kind: u8, // 1 = DONOR, 2 = ACCEPTOR, 3 = ANIONIC_CHELATOR, 4 = AROMATIC_RING, 5 = HYDROPHOBIC
            primary_atom: usize,
            ring_id: Option<usize>,
            is_polar: bool,
        }

        let mut lig_nodes: Vec<LigPharmNode> = Vec::with_capacity(n_lig + 8);
        let mut atom_ring_id = vec![None; n_lig];
        for (r_idx, ring) in self.ligand.aromatic_rings.iter().enumerate() {
            if ring.atom_indices.len() >= 3 {
                let mut c = [0.0_f64; 3];
                let mut valid_cnt = 0_usize;
                for &idx in &ring.atom_indices {
                    if idx < n_lig {
                        c = add3(c, lig_coords[idx]);
                        atom_ring_id[idx] = Some(r_idx);
                        valid_cnt += 1;
                    }
                }
                if valid_cnt >= 3 {
                    c = scale3(c, 1.0 / (valid_cnt as f64));
                    lig_nodes.push(LigPharmNode {
                        coord: c,
                        kind: 4,
                        primary_atom: n_lig + r_idx,
                        ring_id: Some(r_idx),
                        is_polar: false,
                    });
                }
            }
        }

        for i in 0..n_lig {
            let is_don = self.ligand.is_donor[i];
            let is_acc = self.ligand.is_acceptor[i];
            let is_chel = self.ligand.formal_charges.get(i).copied().unwrap_or(0) < 0
                || (is_acc && self.ligand.partial_charges.get(i).copied().unwrap_or(0.0) <= -0.28);
            if is_don {
                lig_nodes.push(LigPharmNode {
                    coord: lig_coords[i],
                    kind: 1,
                    primary_atom: i,
                    ring_id: atom_ring_id[i],
                    is_polar: true,
                });
            }
            if is_acc {
                lig_nodes.push(LigPharmNode {
                    coord: lig_coords[i],
                    kind: if is_chel { 3 } else { 2 },
                    primary_atom: i,
                    ring_id: atom_ring_id[i],
                    is_polar: true,
                });
            } else if !is_don && self.ligand.is_hydrophobic[i] && atom_ring_id[i].is_none() {
                lig_nodes.push(LigPharmNode {
                    coord: lig_coords[i],
                    kind: 5,
                    primary_atom: i,
                    ring_id: None,
                    is_polar: false,
                });
            }
        }

        #[derive(Clone, Copy)]
        struct MatchEdge {
            u_node: usize,
            h_idx: usize,
            weight: f64,
            is_polar: bool,
        }

        let mut edges: Vec<MatchEdge> = Vec::new();
        for (u_idx, node) in lig_nodes.iter().enumerate() {
            for (h_idx, hs) in hotspots.iter().enumerate() {
                let d = norm3(sub3(node.coord, hs.coord));
                if d > 1.60 {
                    continue;
                }
                let type_mult = if hs.is_metal_coord {
                    match node.kind {
                        3 => 1.65,
                        2 => 1.35,
                        _ => 0.0,
                    }
                } else if hs.pharm_type == "ACCEPTOR" {
                    match node.kind {
                        3 => 1.25,
                        2 => 1.15,
                        _ => 0.0,
                    }
                } else if hs.pharm_type == "DONOR" {
                    if node.kind == 1 {
                        1.20
                    } else {
                        0.0
                    }
                } else if hs.pharm_type == "HYDROPHOBIC" {
                    match node.kind {
                        4 => 1.10,
                        5 => 0.78,
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                if type_mult <= 0.0 {
                    continue;
                }
                let u_rad = d / 1.15;
                let w_e = hs.favorable_score.clamp(0.25, 2.50) * type_mult * (-u_rad * u_rad).reference_exp();
                edges.push(MatchEdge {
                    u_node: u_idx,
                    h_idx,
                    weight: w_e,
                    is_polar: node.is_polar || hs.is_metal_coord,
                });
            }
        }

        if edges.is_empty() {
            return 0.0;
        }

        edges.sort_by(|a, b| {
            b.weight
                .partial_cmp(&a.weight)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        edges.truncate(24);
        let m_edges = edges.len();

        let mut compat = vec![0_u32; m_edges];
        for a in 0..m_edges {
            let na = &lig_nodes[edges[a].u_node];
            let ha = &hotspots[edges[a].h_idx];
            for b in (a + 1)..m_edges {
                let nb = &lig_nodes[edges[b].u_node];
                let hb = &hotspots[edges[b].h_idx];
                if edges[a].u_node == edges[b].u_node
                    || na.primary_atom == nb.primary_atom
                    || edges[a].h_idx == edges[b].h_idx
                {
                    continue;
                }
                if let (Some(ra), Some(rb)) = (na.ring_id, nb.ring_id) {
                    if ra == rb && !na.is_polar && !nb.is_polar {
                        continue;
                    }
                }
                let d_lig = norm3(sub3(na.coord, nb.coord));
                let d_hs = norm3(sub3(ha.coord, hb.coord));
                if d_lig >= 2.00 && d_hs >= 2.20 && (d_lig - d_hs).abs() <= 1.20 {
                    compat[a] |= 1_u32 << b;
                    compat[b] |= 1_u32 << a;
                }
            }
        }

        let mut best_constellation = 0.0_f64;

        fn dfs_clique(
            chosen: &mut [usize; 6],
            depth: usize,
            cand_mask: u32,
            sum_w: f64,
            edges: &[MatchEdge],
            compat: &[u32],
            hotspots: &[PocketHotspot],
            best: &mut f64,
        ) {
            if depth > 0 {
                let mut has_polar = false;
                let mut has_apolar = false;
                let mut max_span = 0.0_f64;
                for i in 0..depth {
                    let e_i = &edges[chosen[i]];
                    if e_i.is_polar {
                        has_polar = true;
                    } else {
                        has_apolar = true;
                    }
                    for j in (i + 1)..depth {
                        let d_ij = norm3(sub3(
                            hotspots[e_i.h_idx].coord,
                            hotspots[edges[chosen[j]].h_idx].coord,
                        ));
                        if d_ij > max_span {
                            max_span = d_ij;
                        }
                    }
                }
                let mult = match depth {
                    1 => 0.30,
                    2 => 0.85 * (1.0 + 0.15 * (max_span / 5.0).min(1.5)),
                    _ => {
                        let mut syn = 1.20
                            + 0.18 * ((depth - 2) as f64) * (max_span / 5.5).clamp(0.5, 1.4);
                        if has_polar && has_apolar {
                            syn += 0.22;
                        }
                        syn
                    }
                };
                let score = sum_w * mult;
                if score > *best {
                    *best = score;
                }
            }
            if depth >= 6 || cand_mask == 0 {
                return;
            }

            let mut rem_w = 0.0_f64;
            let mut rem_cnt = 0_usize;
            let mut m_tmp = cand_mask;
            while m_tmp != 0 && rem_cnt < 6 - depth {
                let idx = m_tmp.trailing_zeros() as usize;
                rem_w += edges[idx].weight;
                rem_cnt += 1;
                m_tmp &= m_tmp - 1;
            }
            if (sum_w + rem_w) * 2.15 <= *best {
                return;
            }

            let mut mask = cand_mask;
            while mask != 0 {
                let v = mask.trailing_zeros() as usize;
                let bit = 1_u32 << v;
                mask &= !bit;
                chosen[depth] = v;
                let next_mask = mask & compat[v];
                dfs_clique(
                    chosen,
                    depth + 1,
                    next_mask,
                    sum_w + edges[v].weight,
                    edges,
                    compat,
                    hotspots,
                    best,
                );
            }
        }

        let mut chosen = [0_usize; 6];
        let full_mask = if m_edges == 32 {
            u32::MAX
        } else {
            (1_u32 << m_edges) - 1
        };
        dfs_clique(
            &mut chosen,
            0,
            full_mask,
            0.0,
            &edges,
            &compat,
            hotspots,
            &mut best_constellation,
        );

        4.0 * (best_constellation / 6.0).reference_tanh()
    }

    pub fn evaluate_detailed(
        &self,
        lig_coords: &[[f64; 3]],
        weights_override: Option<&ScoringWeights>,
        pocket_center_override: Option<[f64; 3]>,
    ) -> EnergyBreakdown {
        let mut bd = self
            .evaluate_detailed_with_grad(lig_coords, weights_override, pocket_center_override, false)
            .0;
        let (pop_log, consensus) = self.compute_basin_entropy_features(lig_coords);
        bd.cluster_pop_log = pop_log;
        bd.dual_track_consensus = consensus;
        if !self.walker_basin_coords.is_empty() || !self.track_lbfgs_coords.is_empty() {
            bd.basin_flatness = self.compute_basin_flatness(
                lig_coords,
                weights_override,
                pocket_center_override,
                bd.total,
            );
        }
        bd
    }
}

/// Chemically typed concave site point inside the receptor binding pocket.
#[derive(Debug, Clone)]
pub struct PocketHotspot {
    pub coord: [f64; 3],
    pub pharm_type: &'static str, // "DONOR", "ACCEPTOR", "HYDROPHOBIC"
    pub solid_angle: f64,
    pub favorable_score: f64,
    pub is_metal_coord: bool,
}

/// Precomputed physical, configurational basin entropy, constellation, and pocket-regime features
/// for a single candidate pose.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseRerankFeatures {
    pub steric_gauss: f64,
    pub steric_repulsion: f64,
    pub hbond: f64,
    pub hydrophobic_enclosure: f64,
    pub polar_desolvation: f64,
    pub electrostatic: f64,
    pub mdn_statistical: f64,
    pub internal_strain: f64,
    pub pocket_burial: f64,
    pub e_pi_stacking: f64,
    pub tor_prior_unit: f64,
    pub polar_sat_ratio: f64,
    pub hotspot_polar_tanh: f64,
    pub exposed_frac: f64,
    pub dist_box: f64,
    pub dist_cl: f64,
    pub pb_penalty: f64,
    pub e_metal_chelate: f64,
    pub n_buried_unsat_polar: f64,
    pub hbond_res_diversity: f64,
    pub contact_tightness_ratio: f64,
    pub burial_x_hbond: f64,
    pub burial_x_pi: f64,
    pub cluster_pop_log: f64,
    pub dual_track_consensus: f64,
    pub basin_flatness: f64,
    pub pharmacophore_constellation_score: f64,
    pub g_metal: f64,
    pub g_apolar: f64,
    pub g_flex: f64,
    pub n_heavy: usize,
    pub traj_energy: f64,
    pub pose_centroid: [f64; 3],
}

impl PoseRerankFeatures {
    #[inline]
    pub fn score_with_dist_box(&self, rw: &PoolRerankerWeights, dist_box: f64) -> f64 {
        let e_buf = rw.rep_buffer;
        let rep = self.steric_repulsion;
        let rep_buffered = rw.w_rep_soft * e_buf * (rep / e_buf).reference_tanh()
            + rw.w_rep_hard * (rep - e_buf).max(0.0);

        let db0 = (dist_box - rw.r_box0).max(0.0);
        let db_out = (dist_box - rw.r_box_outer).max(0.0);
        let dcl0 = (self.dist_cl - rw.r_cl0).max(0.0);
        let e_conf =
            rw.w_box * db0 * db0 + rw.w_box_outer * db_out * db_out + rw.w_cl * dcl0 * dcl0;

        let size_scale = if rw.alpha_size.abs() > 1e-9 {
            ((self.n_heavy.max(1) as f64) / 25.0)
                .clamp(0.45, 2.50)
                .reference_powf(rw.alpha_size)
        } else {
            1.0
        };

        let inter_phys = (rw.scale_gauss * self.steric_gauss
            + rw.scale_hbond * self.hbond
            + rw.scale_lipo * self.hydrophobic_enclosure
            + rw.scale_desolv * self.polar_desolvation
            + rw.scale_mdn * self.mdn_statistical
            + rw.scale_burial * self.pocket_burial
            + rw.scale_pi * self.e_pi_stacking
            + rw.scale_elec * self.electrostatic)
            * size_scale;

        let regime_terms = rw.w_constellation * self.pharmacophore_constellation_score
            + self.g_apolar
                * (rw.w_apolar_buried_unsat * self.n_buried_unsat_polar
                    + rw.w_apolar_tightness * self.contact_tightness_ratio)
            + (1.0 - self.g_apolar)
                * rw.w_polar_distinct_hb
                * (self.hbond_res_diversity + 0.5 * self.polar_sat_ratio)
            + self.g_flex
                * rw.w_flex_entropy
                * (self.cluster_pop_log + 0.6 * self.dual_track_consensus);

        inter_phys
            + rep_buffered
            + rw.scale_internal * self.internal_strain
            + rw.w_polar_sat * self.polar_sat_ratio
            + rw.w_torsion_prior * self.tor_prior_unit
            + rw.w_hs_pol * self.hotspot_polar_tanh
            + rw.w_exp_pen * self.exposed_frac
            + rw.w_unsat_polar * self.n_buried_unsat_polar
            + rw.w_hbond_res_diversity * self.hbond_res_diversity
            + rw.w_contact_tightness * self.contact_tightness_ratio
            + rw.w_burial_x_hbond * self.burial_x_hbond
            + rw.w_burial_x_pi * self.burial_x_pi
            + rw.w_cluster_entropy * self.cluster_pop_log
            + rw.w_track_consensus * self.dual_track_consensus
            + rw.w_basin_flatness * self.basin_flatness
            + regime_terms
            + e_conf
            + self.pb_penalty
            + self.e_metal_chelate
    }

    #[inline]
    pub fn score(&self, rw: &PoolRerankerWeights) -> f64 {
        self.score_with_dist_box(rw, self.dist_box)
    }

    #[inline]
    pub fn score_with_box_center(&self, rw: &PoolRerankerWeights, box_center: [f64; 3]) -> f64 {
        let dist_box = norm3(sub3(self.pose_centroid, box_center));
        self.score_with_dist_box(rw, dist_box)
    }
}

/// Regime-Conditioned Pocket-Stratified Candidate-Pool Reranker (`v0.9.0`).
#[derive(Debug, Clone)]
pub struct CandidatePoolReranker {
    pub weights: PoolRerankerWeights,
}

impl CandidatePoolReranker {
    pub fn new(weights: Option<PoolRerankerWeights>) -> Self {
        Self {
            weights: weights.unwrap_or_else(|| PoolRerankerWeights::from_calibrated_json(None)),
        }
    }

    pub fn extract_pose_features(
        pose: &[[f64; 3]],
        scoring_fn: &KITE3ScoringFunction,
        traj_w: &ScoringWeights,
        denom_polar: f64,
        pocket_center: [f64; 3],
        hotspots: &[PocketHotspot],
        hotspot_clusters: &[[f64; 3]],
    ) -> PoseRerankFeatures {
        let n_lig = pose.len();
        let n_rec = scoring_fn.receptor.num_atoms();
        let bd = scoring_fn.evaluate_detailed(pose, Some(traj_w), None);
        let tor_prior_unit =
            scoring_fn.compute_torsion_dihedral_prior_with_grad(pose, 1.0, None);
        let pharmacophore_constellation_score =
            scoring_fn.compute_pharmacophore_constellation_score(pose, hotspots);

        let mut exposed_cnt = 0_usize;
        let mut min_inter_dist = f64::INFINITY;
        let mut min_rel_inter_vdw = f64::INFINITY;
        let mut m_coord_count = 0.0_f64;

        for i in 0..n_lig {
            let mut min_ds = f64::INFINITY;
            let r_lig = scoring_fn.ligand.vdw_radii[i];
            let r_bondi_lig = scoring_fn.ligand.bondi_radii[i];
            let lig_acc = scoring_fn.ligand.is_acceptor[i];
            let lig_metal = scoring_fn.ligand.is_metal[i];

            for a in 0..n_rec {
                let d = norm3(sub3(pose[i], scoring_fn.receptor.coords_ref[a]));
                if d < min_inter_dist {
                    min_inter_dist = d;
                }
                if !lig_metal && !scoring_fn.receptor.is_metal[a] {
                    let rel_vdw = d / (r_bondi_lig + scoring_fn.receptor.bondi_radii[a]).max(1e-6);
                    if rel_vdw < min_rel_inter_vdw {
                        min_rel_inter_vdw = rel_vdw;
                    }
                }
                let ds = d - (r_lig + scoring_fn.receptor.vdw_radii[a]);
                if ds < min_ds {
                    min_ds = ds;
                }
                if scoring_fn.has_metal_site {
                    let metal_pair = (lig_acc && scoring_fn.is_active_metal[a])
                        || (lig_metal && scoring_fn.receptor.is_acceptor[a]);
                    if metal_pair {
                        let m_arg = (ds + 0.65) / 0.35;
                        m_coord_count += (-m_arg * m_arg).reference_exp();
                    }
                }
            }
            if min_ds > 1.20 {
                exposed_cnt += 1;
            }
        }

        let exposed_frac = (exposed_cnt as f64) / (n_lig.max(1) as f64);
        let mut pb_penalty = 500.0 * (1.76 - min_inter_dist).max(0.0);
        let mut min_rel_intra_vdw = f64::INFINITY;

        if !scoring_fn.ligand.nonbonded_pairs.is_empty() {
            let mut min_int_dist = f64::INFINITY;
            for &[u, v] in &scoring_fn.ligand.nonbonded_pairs {
                let d = norm3(sub3(pose[u], pose[v]));
                if d < min_int_dist {
                    min_int_dist = d;
                }
                if scoring_fn.ligand.topo_dist[u][v] >= 4 {
                    let rel_int = d
                        / (scoring_fn.ligand.bondi_radii[u] + scoring_fn.ligand.bondi_radii[v])
                            .max(1e-6);
                    if rel_int < min_rel_intra_vdw {
                        min_rel_intra_vdw = rel_int;
                    }
                }
            }
            pb_penalty += 500.0 * (1.81 - min_int_dist).max(0.0);
        }

        if min_rel_inter_vdw < 0.75 || min_rel_intra_vdw < 0.72 {
            pb_penalty += 80.0
                + 500.0 * (0.75 - min_rel_inter_vdw).max(0.0)
                + 500.0 * (0.72 - min_rel_intra_vdw).max(0.0);
        }
        if bd.dual_track_consensus < -1.0 {
            pb_penalty += 3.20;
        }

        let inv_n = 1.0 / (n_lig.max(1) as f64);
        let mut pose_c = [0.0_f64; 3];
        for &p in pose {
            pose_c = add3(pose_c, p);
        }
        pose_c = scale3(pose_c, inv_n);

        let dist_box = norm3(sub3(pose_c, pocket_center));
        let dist_cl = if !hotspot_clusters.is_empty() {
            hotspot_clusters
                .iter()
                .map(|&cl| norm3(sub3(pose_c, cl)))
                .fold(f64::INFINITY, f64::min)
        } else {
            dist_box
        };

        let mut hotspot_polar_match = 0.0_f64;
        if !hotspots.is_empty() {
            for h in hotspots {
                for i in 0..n_lig {
                    let match_ok = if h.is_metal_coord || h.pharm_type == "ACCEPTOR" {
                        scoring_fn.ligand.is_acceptor[i]
                    } else if h.pharm_type == "DONOR" {
                        scoring_fn.ligand.is_donor[i]
                    } else {
                        false
                    };
                    if match_ok {
                        let d = norm3(sub3(pose[i], h.coord)) / 1.75;
                        hotspot_polar_match += (-d * d).reference_exp() * h.favorable_score;
                    }
                }
            }
        }

        // Bidentate metal chelation saturation (capped at -5.0 kcal/mol)
        let m_coord_sat = m_coord_count.min(2.2);
        let e_metal_chelate = if scoring_fn.has_metal_site {
            (-2.20 * m_coord_sat - 1.50 * (m_coord_sat - 1.15).max(0.0)).max(-5.0)
        } else {
            0.0
        };

        let polar_sat_ratio = (-bd.hbond / denom_polar).clamp(0.0, 2.5);
        let burial_norm = (-bd.pocket_burial / (n_lig.max(1) as f64)).clamp(0.0, 1.5);
        let burial_x_hbond = burial_norm * polar_sat_ratio
            + 0.35 * (bd.receptor_unsat_polar_relief / denom_polar).clamp(0.0, 2.5);
        let n_pi_groups = (scoring_fn.ligand.aromatic_rings.len() + scoring_fn.lig_cations.len())
            .max(1) as f64;
        let burial_x_pi = burial_norm * (-bd.e_pi_stacking / n_pi_groups).clamp(0.0, 3.0);

        let unsat_polar_norm = (bd.n_buried_unsat_polar / denom_polar).clamp(0.0, 2.5);
        let hbond_res_div = (bd.n_distinct_hbond_residues as f64)
            + 0.50 * ((bd.n_distinct_hbond_residues.saturating_sub(1)) as f64).min(3.0);

        // Smooth Pocket-Regime Gating indicators (crystal-free, cavity-centered)
        let ref_cavity_c = if !hotspot_clusters.is_empty() {
            let mut sum_cl = [0.0_f64; 3];
            for &cl in hotspot_clusters {
                sum_cl = add3(sum_cl, cl);
            }
            scale3(sum_cl, 1.0 / (hotspot_clusters.len() as f64))
        } else {
            pocket_center
        };
        let apolar_ratio = scoring_fn.compute_pocket_apolar_ratio(ref_cavity_c);
        let g_metal = if scoring_fn.has_metal_site { 1.0 } else { 0.0 };
        let g_apolar = ((apolar_ratio - 0.58) / 0.15).clamp(0.0, 1.0);
        let g_flex = ((scoring_fn.ligand.num_torsions() as f64 - 5.0) / 6.0).clamp(0.0, 1.0);

        PoseRerankFeatures {
            steric_gauss: bd.steric_gauss,
            steric_repulsion: bd.steric_repulsion,
            hbond: bd.hbond,
            hydrophobic_enclosure: bd.hydrophobic_enclosure,
            polar_desolvation: bd.polar_desolvation,
            electrostatic: bd.electrostatic,
            mdn_statistical: bd.mdn_statistical,
            internal_strain: bd.internal_strain,
            pocket_burial: bd.pocket_burial,
            e_pi_stacking: bd.e_pi_stacking,
            tor_prior_unit,
            polar_sat_ratio,
            hotspot_polar_tanh: (hotspot_polar_match / 3.5).reference_tanh(),
            exposed_frac,
            dist_box,
            dist_cl,
            pb_penalty,
            e_metal_chelate,
            n_buried_unsat_polar: unsat_polar_norm,
            hbond_res_diversity: hbond_res_div,
            contact_tightness_ratio: bd.contact_tightness_ratio,
            burial_x_hbond,
            burial_x_pi,
            cluster_pop_log: bd.cluster_pop_log,
            dual_track_consensus: bd.dual_track_consensus,
            basin_flatness: bd.basin_flatness,
            pharmacophore_constellation_score,
            g_metal,
            g_apolar,
            g_flex,
            n_heavy: n_lig,
            traj_energy: bd.total,
            pose_centroid: pose_c,
        }
    }

    pub fn extract_pool_features(
        poses: &[Vec<[f64; 3]>],
        scoring_fn: &KITE3ScoringFunction,
        pocket_center: [f64; 3],
        hotspots: &[PocketHotspot],
        hotspot_clusters: &[[f64; 3]],
    ) -> Vec<PoseRerankFeatures> {
        let mut traj_w = ScoringWeights::trajectory_defaults();
        traj_w.w_torsion_prior = 0.0;
        let n_polar_lig = (0..scoring_fn.ligand.num_atoms())
            .filter(|&i| scoring_fn.ligand.is_donor[i] || scoring_fn.ligand.is_acceptor[i])
            .count();
        let denom_polar = (n_polar_lig as f64).max(2.0);

        let mut feats: Vec<PoseRerankFeatures> = poses
            .par_iter()
            .map(|pose| {
                Self::extract_pose_features(
                    pose,
                    scoring_fn,
                    &traj_w,
                    denom_polar,
                    pocket_center,
                    hotspots,
                    hotspot_clusters,
                )
            })
            .collect();

        // Trajectory Energy Sanity Gate: penalize severely clashing poses
        let min_traj_e = feats
            .iter()
            .map(|f| f.traj_energy)
            .fold(f64::INFINITY, f64::min);
        for pf in &mut feats {
            if pf.traj_energy > 2.0 || pf.traj_energy > min_traj_e + 15.0 {
                pf.pb_penalty += 50.0 + 2.0 * (pf.traj_energy - min_traj_e).max(0.0);
            }
        }
        feats
    }

    pub fn compute_rerank_scores(
        &self,
        poses: &[Vec<[f64; 3]>],
        scoring_fn: &KITE3ScoringFunction,
        pocket_center: [f64; 3],
        hotspots: &[PocketHotspot],
        hotspot_clusters: &[[f64; 3]],
    ) -> Vec<f64> {
        let rw = &self.weights;
        let feats_vec = Self::extract_pool_features(
            poses,
            scoring_fn,
            pocket_center,
            hotspots,
            hotspot_clusters,
        );
        feats_vec.iter().map(|pf| pf.score(rw)).collect()
    }

    pub fn rerank_pool(
        &self,
        poses: &[Vec<[f64; 3]>],
        energies: &[f64],
        q_states: &[Vec<f64>],
        scoring_fn: &KITE3ScoringFunction,
        pocket_center: [f64; 3],
        hotspots: &[PocketHotspot],
        hotspot_clusters: &[[f64; 3]],
        rmsd_cutoff: f64,
        max_poses: usize,
    ) -> (Vec<Vec<[f64; 3]>>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
        let (p, e, q, rr, _) = self.rerank_pool_with_indices(
            poses,
            energies,
            q_states,
            scoring_fn,
            pocket_center,
            hotspots,
            hotspot_clusters,
            rmsd_cutoff,
            max_poses,
        );
        (p, e, q, rr)
    }

    pub fn rerank_pool_with_indices(
        &self,
        poses: &[Vec<[f64; 3]>],
        energies: &[f64],
        q_states: &[Vec<f64>],
        scoring_fn: &KITE3ScoringFunction,
        pocket_center: [f64; 3],
        hotspots: &[PocketHotspot],
        hotspot_clusters: &[[f64; 3]],
        rmsd_cutoff: f64,
        max_poses: usize,
    ) -> (
        Vec<Vec<[f64; 3]>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<f64>,
        Vec<usize>,
    ) {
        if poses.len() <= 1 {
            return (
                poses.to_vec(),
                energies.to_vec(),
                q_states.to_vec(),
                energies.to_vec(),
                (0..poses.len()).collect(),
            );
        }

        let rerank_scores = self.compute_rerank_scores(
            poses,
            scoring_fn,
            pocket_center,
            hotspots,
            hotspot_clusters,
        );
        let mut order: Vec<usize> = (0..poses.len()).collect();
        order.sort_by(|&a, &b| {
            rerank_scores[a]
                .partial_cmp(&rerank_scores[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut keep_indices: Vec<usize> = Vec::new();
        for idx in order {
            let cand = &poses[idx];
            let mut is_distinct = true;
            for &kept in &keep_indices {
                let ref_p = &poses[kept];
                let n = cand.len().max(1) as f64;
                let sum_sq: f64 = cand
                    .iter()
                    .zip(ref_p.iter())
                    .map(|(&a, &b)| {
                        let d = sub3(a, b);
                        dot3(d, d)
                    })
                    .sum();
                if (sum_sq / n).sqrt() < rmsd_cutoff {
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
            keep_indices.iter().map(|&i| poses[i].clone()).collect(),
            keep_indices.iter().map(|&i| energies[i]).collect(),
            keep_indices.iter().map(|&i| q_states[i].clone()).collect(),
            keep_indices.iter().map(|&i| rerank_scores[i]).collect(),
            keep_indices,
        )
    }

    pub fn rerank_groove_pool(
        &self,
        poses: &[Vec<[f64; 3]>],
        energies: &[f64],
        q_states: &[Vec<f64>],
        scoring_fn: &KITE3ScoringFunction,
        pocket_center: [f64; 3],
        hotspots: &[PocketHotspot],
        hotspot_clusters: &[[f64; 3]],
        rmsd_cutoff: f64,
        max_poses: usize,
    ) -> (Vec<Vec<[f64; 3]>>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
        let (poses_rr, e_rr, q_rr, rr_scores) = self.rerank_pool(
            poses,
            energies,
            q_states,
            scoring_fn,
            pocket_center,
            hotspots,
            hotspot_clusters,
            rmsd_cutoff,
            max_poses,
        );
        let lig = &scoring_fn.ligand;
        if poses_rr.len() <= 1 || lig.num_atoms() < 34 {
            return (poses_rr, e_rr, q_rr, rr_scores);
        }

        let hs_w_sum: f64 = hotspots
            .iter()
            .map(|h| h.favorable_score.max(1e-4))
            .sum::<f64>()
            .max(1e-6);

        let mut groove_scores = Vec::with_capacity(poses_rr.len());
        for (p_idx, pose) in poses_rr.iter().enumerate() {
            let inv_n = 1.0 / (pose.len().max(1) as f64);
            let mut mean_p = [0.0_f64; 3];
            for &pt in pose {
                mean_p = add3(mean_p, pt);
            }
            mean_p = scale3(mean_p, inv_n);
            let dist_cavity = if !hotspot_clusters.is_empty() {
                hotspot_clusters
                    .iter()
                    .map(|&cl| norm3(sub3(mean_p, cl)))
                    .fold(f64::INFINITY, f64::min)
            } else {
                norm3(sub3(mean_p, pocket_center))
            };
            let db_ex = (dist_cavity - 3.00).max(0.0);
            let mut g_score = rr_scores[p_idx] + 0.20 * db_ex * db_ex;

            if !hotspots.is_empty() && lig.num_torsions() >= 8 {
                let mut hs_cov = 0.0_f64;
                for h in hotspots {
                    let w_h = h.favorable_score.max(1e-4) / hs_w_sum;
                    let min_d = pose
                        .iter()
                        .map(|&pt| norm3(sub3(pt, h.coord)))
                        .fold(f64::INFINITY, f64::min);
                    let arg = (min_d - 1.2).max(0.0) / 1.5;
                    hs_cov += (-arg * arg).reference_exp() * w_h;
                }
                g_score -= 22.0 * hs_cov;
            }
            groove_scores.push(g_score);
        }

        let mut ord: Vec<usize> = (0..poses_rr.len()).collect();
        ord.sort_by(|&a, &b| {
            groove_scores[a]
                .partial_cmp(&groove_scores[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        (
            ord.iter().map(|&i| poses_rr[i].clone()).collect(),
            ord.iter().map(|&i| e_rr[i]).collect(),
            ord.iter().map(|&i| q_rr[i].clone()).collect(),
            ord.iter().map(|&i| groove_scores[i]).collect(),
        )
    }
}
