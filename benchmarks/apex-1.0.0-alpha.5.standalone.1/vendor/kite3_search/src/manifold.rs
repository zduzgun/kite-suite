//! Differentiable Product Manifold M = R^3 x SO(3) x T^m and Analytical Adjoint Kinematics.
//!
//! Implements the Taylor-stabilized Rodrigues exponential and logarithmic maps on SO(3),
//! sequential torsion-tree forward kinematics, exact analytical O(N * m) adjoint backward
//! kinematics from Cartesian atom forces, 3x3 symmetric Jacobi eigendecomposition, and
//! Kabsch SE(3) optimal superposition.

use apex_math::ReferenceMath;
use crate::io::{MoleculeTopology, RotatableBondSpec};

#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

#[inline]
pub fn matvec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        dot3(m[0], v),
        dot3(m[1], v),
        dot3(m[2], v),
    ]
}

#[inline]
pub fn matvec3_t(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub fn transpose3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
pub fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Maps a 3D vector `omega` to its skew-symmetric matrix `[omega]_x` in `so(3)`.
#[inline]
pub fn skew_symmetric(omega: [f64; 3]) -> [[f64; 3]; 3] {
    let [wx, wy, wz] = omega;
    [
        [0.0, -wz, wy],
        [wz, 0.0, -wx],
        [-wy, wx, 0.0],
    ]
}

/// Taylor-stabilized Rodrigues exponential map `exp: so(3) -> SO(3)`.
pub fn so3_exp_map(omega: [f64; 3]) -> [[f64; 3]; 3] {
    let theta_sq = norm_sq3(omega);
    let theta = theta_sq.max(1e-32).sqrt();
    let (c1, c2) = if theta < 1e-4 {
        (
            1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
            0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        )
    } else {
        { let (s, c) = apex_math::kite3_sin_cos(theta); (s / theta, (1.0 - c) / theta_sq) }
    };

    let k = skew_symmetric(omega);
    let k2 = matmul3(&k, &k);
    let mut r = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        r[i][i] = 1.0;
        for j in 0..3 {
            r[i][j] += c1 * k[i][j] + c2 * k2[i][j];
        }
    }
    r
}

/// Computes `R = exp([omega]_x)` and the three analytical matrix derivatives `dR / d(omega_a)`.
pub fn so3_exp_map_with_jacobian(omega: [f64; 3]) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let theta_sq = norm_sq3(omega);
    let theta = theta_sq.max(1e-32).sqrt();
    let (c1, c2, g1, g2) = if theta < 1e-3 {
        let t4 = theta_sq * theta_sq;
        (
            1.0 - theta_sq / 6.0 + t4 / 120.0,
            0.5 - theta_sq / 24.0 + t4 / 720.0,
            -1.0 / 6.0 + theta_sq / 60.0 - t4 / 2520.0,
            -1.0 / 24.0 + theta_sq / 360.0 - t4 / 13440.0,
        )
    } else {
        let (s,c) = apex_math::kite3_sin_cos(theta);
        (
            s / theta,
            (1.0 - c) / theta_sq,
            (theta * c - s) / (2.0 * theta * theta_sq),
            (theta * s - 2.0 * (1.0 - c)) / (2.0 * theta_sq * theta_sq),
        )
    };

    let k = skew_symmetric(omega);
    let k2 = matmul3(&k, &k);
    let mut r = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        r[i][i] = 1.0;
        for j in 0..3 {
            r[i][j] += c1 * k[i][j] + c2 * k2[i][j];
        }
    }

    let basis_e: [[[f64; 3]; 3]; 3] = [
        skew_symmetric([1.0, 0.0, 0.0]),
        skew_symmetric([0.0, 1.0, 0.0]),
        skew_symmetric([0.0, 0.0, 1.0]),
    ];

    let mut dr = [[[0.0_f64; 3]; 3]; 3];
    for a in 0..3 {
        let ea = &basis_e[a];
        let ea_k = matmul3(ea, &k);
        let k_ea = matmul3(&k, ea);
        let two_wa_g1 = 2.0 * omega[a] * g1;
        let two_wa_g2 = 2.0 * omega[a] * g2;
        for i in 0..3 {
            for j in 0..3 {
                dr[a][i][j] = two_wa_g1 * k[i][j]
                    + c1 * ea[i][j]
                    + two_wa_g2 * k2[i][j]
                    + c2 * (ea_k[i][j] + k_ea[i][j]);
            }
        }
    }

    (r, dr)
}

/// Logarithmic map `log: SO(3) -> so(3)` returning axis-angle vector `omega` in radians.
/// Numerically stable across `[0, pi]`, including the `theta -> pi` (`tr(R) -> -1`) singularity.
pub fn so3_log_map(r: &[[f64; 3]; 3]) -> [f64; 3] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let v_skew = [
        r[2][1] - r[1][2],
        r[0][2] - r[2][0],
        r[1][0] - r[0][1],
    ];
    let skew_norm = norm3(v_skew);
    let sin_theta = 0.5 * skew_norm;
    let theta = sin_theta.reference_atan2(cos_theta);

    if theta < 1e-4 {
        let scale = 0.5 + (theta * theta) / 12.0;
        scale3(v_skew, scale)
    } else if theta < std::f64::consts::PI - 1e-3 {
        let scale = theta / skew_norm.max(1e-15);
        scale3(v_skew, scale)
    } else {
        // Near pi (theta >= pi - 1e-3): extract unit axis u from symmetric matrix
        // B = 0.5 * (R + R^T) - cos(theta) * I = (1 - cos(theta)) * (u * u^T).
        let b = [
            [
                r[0][0] - cos_theta,
                0.5 * (r[0][1] + r[1][0]),
                0.5 * (r[0][2] + r[2][0]),
            ],
            [
                0.5 * (r[1][0] + r[0][1]),
                r[1][1] - cos_theta,
                0.5 * (r[1][2] + r[2][1]),
            ],
            [
                0.5 * (r[2][0] + r[0][2]),
                0.5 * (r[2][1] + r[1][2]),
                r[2][2] - cos_theta,
            ],
        ];
        let mut best_col = 0usize;
        let mut best_norm_sq = -1.0_f64;
        for col in 0..3 {
            let nsq = b[0][col] * b[0][col] + b[1][col] * b[1][col] + b[2][col] * b[2][col];
            if nsq > best_norm_sq {
                best_norm_sq = nsq;
                best_col = col;
            }
        }
        let col_vec = [b[0][best_col], b[1][best_col], b[2][best_col]];
        let col_norm = best_norm_sq.max(0.0).sqrt();
        let mut u = if col_norm > 1e-15 {
            scale3(col_vec, 1.0 / col_norm)
        } else {
            let mut fallback = [0.0; 3];
            fallback[best_col] = 1.0;
            fallback
        };
        let dot_skew = dot3(u, v_skew);
        if dot_skew < -1e-14 {
            u = scale3(u, -1.0);
        } else if dot_skew.abs() <= 1e-14 && u[best_col] < 0.0 {
            u = scale3(u, -1.0);
        }
        scale3(u, theta)
    }
}

/// Alias for `so3_log_map`.
#[inline]
pub fn so3_log(r: &[[f64; 3]; 3]) -> [f64; 3] {
    so3_log_map(r)
}

/// Rotates a 3D point around a directed bond axis `(origin, axis_unit)` by `angle` (radians).
#[inline]
pub fn rodrigues_axis_angle(
    pt: [f64; 3],
    origin: [f64; 3],
    axis_unit: [f64; 3],
    angle: f64,
) -> [f64; 3] {
    let rel = sub3(pt, origin);
    let (sin_a, cos_a) = apex_math::kite3_sin_cos(angle);
    let dot = dot3(axis_unit, rel);
    let cross = cross3(axis_unit, rel);
    let rot_rel = [
        rel[0] * cos_a + cross[0] * sin_a + axis_unit[0] * dot * (1.0 - cos_a),
        rel[1] * cos_a + cross[1] * sin_a + axis_unit[1] * dot * (1.0 - cos_a),
        rel[2] * cos_a + cross[2] * sin_a + axis_unit[2] * dot * (1.0 - cos_a),
    ];
    add3(origin, rot_rel)
}

/// Exact 3x3 symmetric Jacobi eigensolver returning descending `(eigenvalues, eigenvectors_columns)`.
/// Ensures `det(V) = +1` (right-handed principal frame).
pub fn eigen_sym_3x3(sym_mat: &[[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = *sym_mat;
    let mut v = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];

    let pairs = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..16 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-15 {
            break;
        }
        for &(p, q) in &pairs {
            let apq = a[p][q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let apr = a[p][r];
            let aqr = a[q][r];
            a[p][r] = c * apr - s * aqr;
            a[r][p] = a[p][r];
            a[q][r] = s * apr + c * aqr;
            a[r][q] = a[q][r];

            for i in 0..3 {
                let vip = v[i][p];
                let viq = v[i][q];
                v[i][p] = c * vip - s * viq;
                v[i][q] = s * vip + c * viq;
            }
        }
    }

    let mut idx = [0_usize, 1, 2];
    let evals_raw = [a[0][0], a[1][1], a[2][2]];
    idx.sort_by(|&i, &j| {
        evals_raw[j]
            .partial_cmp(&evals_raw[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let evals = [evals_raw[idx[0]], evals_raw[idx[1]], evals_raw[idx[2]]];
    let mut evecs = [
        [v[0][idx[0]], v[0][idx[1]], v[0][idx[2]]],
        [v[1][idx[0]], v[1][idx[1]], v[1][idx[2]]],
        [v[2][idx[0]], v[2][idx[1]], v[2][idx[2]]],
    ];

    if det3(&evecs) < 0.0 {
        for i in 0..3 {
            evecs[i][2] = -evecs[i][2];
        }
    }
    (evals, evecs)
}

/// Optimal Kabsch SE(3) alignment of `mobile` onto `target`.
/// Returns `(aligned_coords, R_world, t_world)` where `x_aligned = R_world * x_mobile + t_world`.
pub fn kabsch_align(
    mobile: &[[f64; 3]],
    target: &[[f64; 3]],
) -> (Vec<[f64; 3]>, [[f64; 3]; 3], [f64; 3]) {
    let n = mobile.len().min(target.len());
    if n == 0 {
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        return (Vec::new(), eye, [0.0; 3]);
    }
    let inv_n = 1.0 / (n as f64);
    let mut mu_p = [0.0_f64; 3];
    let mut mu_q = [0.0_f64; 3];
    for i in 0..n {
        mu_p = add3(mu_p, mobile[i]);
        mu_q = add3(mu_q, target[i]);
    }
    mu_p = scale3(mu_p, inv_n);
    mu_q = scale3(mu_q, inv_n);

    // Covariance matrix H = sum_i (P_i - mu_P) (Q_i - mu_Q)^T
    let mut h = [[0.0_f64; 3]; 3];
    for k in 0..n {
        let dp = sub3(mobile[k], mu_p);
        let dq = sub3(target[k], mu_q);
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += dp[i] * dq[j];
            }
        }
    }
    // SVD of 3x3 matrix H via symmetric eigendecomposition of H^T H
    let ht = transpose3(&h);
    let hth = matmul3(&ht, &h);
    let (evals, v_mat) = eigen_sym_3x3(&hth);

    // Construct U columns u_k = H v_k / sigma_k
    let mut u_mat = [[0.0_f64; 3]; 3];
    let v0 = [v_mat[0][0], v_mat[1][0], v_mat[2][0]];
    let v1 = [v_mat[0][1], v_mat[1][1], v_mat[2][1]];
    let hv0 = matvec3(&h, v0);
    let hv1 = matvec3(&h, v1);

    let n0 = norm3(hv0);
    let u0 = if n0 > 1e-9 {
        scale3(hv0, 1.0 / n0)
    } else {
        [1.0, 0.0, 0.0]
    };

    let hv1_orth = sub3(hv1, scale3(u0, dot3(hv1, u0)));
    let n1 = norm3(hv1_orth);
    let u1 = if n1 > 1e-9 {
        scale3(hv1_orth, 1.0 / n1)
    } else {
        let cand = if u0[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let orth = sub3(cand, scale3(u0, dot3(cand, u0)));
        scale3(orth, 1.0 / norm3(orth).max(1e-12))
    };

    let _ = evals;
    let u2 = cross3(u0, u1);
    for i in 0..3 {
        u_mat[i][0] = u0[i];
        u_mat[i][1] = u1[i];
        u_mat[i][2] = u2[i];
    }

    // R_world = V * D * U^T so that R_world * (p - mu_p) aligns with (q - mu_q)
    let ut = transpose3(&u_mat);
    let v_ut = matmul3(&v_mat, &ut);
    let d_sign = if det3(&v_ut) < 0.0 { -1.0 } else { 1.0 };
    let v_d = [
        [v_mat[0][0], v_mat[0][1], v_mat[0][2] * d_sign],
        [v_mat[1][0], v_mat[1][1], v_mat[1][2] * d_sign],
        [v_mat[2][0], v_mat[2][1], v_mat[2][2] * d_sign],
    ];
    let r_world = matmul3(&v_d, &ut);
    let t_world = sub3(mu_q, matvec3(&r_world, mu_p));

    let aligned: Vec<[f64; 3]> = mobile
        .iter()
        .map(|&p| add3(matvec3(&r_world, p), t_world))
        .collect();
    (aligned, r_world, t_world)
}

/// Computes signed tetrahedral volumes for chiral centers `[center, n1, n2, n3]`.
pub fn compute_chiral_volumes(coords: &[[f64; 3]], chiral_quads: &[[usize; 4]]) -> Vec<f64> {
    chiral_quads
        .iter()
        .map(|&[c_idx, n1, n2, n3]| {
            let c = coords[c_idx];
            let v1 = sub3(coords[n1], c);
            let v2 = sub3(coords[n2], c);
            let v3 = sub3(coords[n3], c);
            dot3(cross3(v1, v2), v3)
        })
        .collect()
}

/// Standalone forward kinematics on `R^3 x SO(3) x T^m`.
pub fn forward_kinematics(
    base_coords: &[[f64; 3]],
    t: [f64; 3],
    omega: [f64; 3],
    theta: &[f64],
    torsions: &[RotatableBondSpec],
) -> Vec<[f64; 3]> {
    let n = base_coords.len();
    if n == 0 {
        return Vec::new();
    }
    let inv_n = 1.0 / (n as f64);
    let mut c0 = [0.0_f64; 3];
    for &p in base_coords {
        c0 = add3(c0, p);
    }
    c0 = scale3(c0, inv_n);

    let mut coords: Vec<[f64; 3]> = base_coords.iter().map(|&p| sub3(p, c0)).collect();

    for (k, spec) in torsions.iter().enumerate() {
        let angle = theta.get(k).copied().unwrap_or(0.0);
        if angle.abs() < 1e-12 {
            continue;
        }
        let u_pos = coords[spec.pivot_u];
        let v_pos = coords[spec.pivot_v];
        let bond_vec = sub3(v_pos, u_pos);
        let norm_b = norm3(bond_vec).max(1e-8);
        let axis_unit = scale3(bond_vec, 1.0 / norm_b);
        for &idx in &spec.downstream_indices {
            coords[idx] = rodrigues_axis_angle(coords[idx], u_pos, axis_unit, angle);
        }
    }

    let mut mean_int = [0.0_f64; 3];
    for &p in &coords {
        mean_int = add3(mean_int, p);
    }
    mean_int = scale3(mean_int, inv_n);
    for p in &mut coords {
        *p = sub3(*p, mean_int);
    }

    let r_mat = so3_exp_map(omega);
    let offset = add3(c0, t);
    for p in &mut coords {
        *p = add3(matvec3(&r_mat, *p), offset);
    }
    coords
}

/// Differentiable Forward & Analytical Adjoint Backward Kinematics on `M = R^3 x SO(3) x T^m`.
#[derive(Debug, Clone)]
pub struct TorsionManifold {
    pub initial_centroid: [f64; 3],
    pub coords_centered: Vec<[f64; 3]>,
    pub rotatable_bonds: Vec<RotatableBondSpec>,
    pub orthogonalize_torsions: bool,
}

impl TorsionManifold {
    pub fn new(topology: &MoleculeTopology, orthogonalize_torsions: bool) -> Self {
        let n = topology.num_atoms().max(1) as f64;
        let mut c0 = [0.0_f64; 3];
        for &p in &topology.coords_ref {
            c0 = add3(c0, p);
        }
        c0 = scale3(c0, 1.0 / n);
        let coords_centered = topology
            .coords_ref
            .iter()
            .map(|&p| sub3(p, c0))
            .collect();

        Self {
            initial_centroid: c0,
            coords_centered,
            rotatable_bonds: topology.rotatable_bonds.clone(),
            orthogonalize_torsions,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        6 + self.rotatable_bonds.len()
    }

    /// Maps state vector `q = [r (3), omega (3), theta (m)]` to 3D world coordinates `(N, 3)`.
    pub fn forward(&self, q: &[f64]) -> Vec<[f64; 3]> {
        let n = self.coords_centered.len();
        if n == 0 {
            return Vec::new();
        }
        let r = [q[0], q[1], q[2]];
        let omega = [q[3], q[4], q[5]];
        let thetas = &q[6..];

        let mut coords = self.coords_centered.clone();
        for (k, spec) in self.rotatable_bonds.iter().enumerate() {
            let angle = thetas.get(k).copied().unwrap_or(0.0);
            if angle.abs() < 1e-12 {
                continue;
            }
            let u_pos = coords[spec.pivot_u];
            let v_pos = coords[spec.pivot_v];
            let bond_vec = sub3(v_pos, u_pos);
            let norm_b = norm3(bond_vec).max(1e-8);
            let axis_unit = scale3(bond_vec, 1.0 / norm_b);
            for &idx in &spec.downstream_indices {
                coords[idx] = rodrigues_axis_angle(coords[idx], u_pos, axis_unit, angle);
            }
        }

        if self.orthogonalize_torsions && !self.rotatable_bonds.is_empty() {
            let (aligned, _, _) = kabsch_align(&coords, &self.coords_centered);
            coords = aligned;
        } else {
            let inv_n = 1.0 / (n as f64);
            let mut mean_c = [0.0_f64; 3];
            for &p in &coords {
                mean_c = add3(mean_c, p);
            }
            mean_c = scale3(mean_c, inv_n);
            for p in &mut coords {
                *p = sub3(*p, mean_c);
            }
        }

        let r_mat = so3_exp_map(omega);
        let offset = add3(self.initial_centroid, r);
        for p in &mut coords {
            *p = add3(matvec3(&r_mat, *p), offset);
        }
        coords
    }

    /// Computes world coordinates `X(q)` and provides a closure/method to pull back Cartesian
    /// atom gradients `g_i = dE / dx_i` to manifold gradient `dE / dq` in `O(N * m)` time.
    pub fn backward_from_atom_grads(&self, q: &[f64], atom_grads: &[[f64; 3]]) -> Vec<f64> {
        let n = self.coords_centered.len();
        let m = self.rotatable_bonds.len();
        let mut grad_q = vec![0.0_f64; 6 + m];
        if n == 0 {
            return grad_q;
        }

        let omega = [q[3], q[4], q[5]];
        let thetas = &q[6..];

        // 1. Translation gradient: sum_i g_i
        let mut sum_g = [0.0_f64; 3];
        for &g in atom_grads {
            sum_g = add3(sum_g, g);
        }
        grad_q[0] = sum_g[0];
        grad_q[1] = sum_g[1];
        grad_q[2] = sum_g[2];

        // 2. Reconstruct internal coordinates after torsion tree
        let mut x_int = self.coords_centered.clone();
        for (k, spec) in self.rotatable_bonds.iter().enumerate() {
            let angle = thetas.get(k).copied().unwrap_or(0.0);
            if angle.abs() < 1e-12 {
                continue;
            }
            let u_pos = x_int[spec.pivot_u];
            let v_pos = x_int[spec.pivot_v];
            let bond_vec = sub3(v_pos, u_pos);
            let norm_b = norm3(bond_vec).max(1e-8);
            let axis_unit = scale3(bond_vec, 1.0 / norm_b);
            for &idx in &spec.downstream_indices {
                x_int[idx] = rodrigues_axis_angle(x_int[idx], u_pos, axis_unit, angle);
            }
        }

        let inv_n = 1.0 / (n as f64);
        let mut mean_int = [0.0_f64; 3];
        for &p in &x_int {
            mean_int = add3(mean_int, p);
        }
        mean_int = scale3(mean_int, inv_n);
        let x_bar: Vec<[f64; 3]> = x_int.iter().map(|&p| sub3(p, mean_int)).collect();

        // 3. Rotation gradient dE / d(omega) via exact analytical dR / d(omega_a)
        let (r_mat, dr_mat) = so3_exp_map_with_jacobian(omega);
        let mut de_dr = [[0.0_f64; 3]; 3];
        for i in 0..n {
            let g = atom_grads[i];
            let xb = x_bar[i];
            for r_i in 0..3 {
                for c_i in 0..3 {
                    de_dr[r_i][c_i] += g[r_i] * xb[c_i];
                }
            }
        }
        for a in 0..3 {
            let mut s = 0.0_f64;
            for r_i in 0..3 {
                for c_i in 0..3 {
                    s += de_dr[r_i][c_i] * dr_mat[a][r_i][c_i];
                }
            }
            grad_q[3 + a] = s;
        }

        // 4. Pull atom forces back to internal frame and project out zero-COM mean force
        let mut g_int: Vec<[f64; 3]> = atom_grads.iter().map(|&g| matvec3_t(&r_mat, g)).collect();
        let mut mean_g_int = [0.0_f64; 3];
        for &g in &g_int {
            mean_g_int = add3(mean_g_int, g);
        }
        mean_g_int = scale3(mean_g_int, inv_n);
        for g in &mut g_int {
            *g = sub3(*g, mean_g_int);
        }

        // 5. Exact O(N * m) analytical adjoint torsion gradients on the kinematic tree
        for (k, spec) in self.rotatable_bonds.iter().enumerate() {
            let u_pos = x_int[spec.pivot_u];
            let v_pos = x_int[spec.pivot_v];
            let bond_vec = sub3(v_pos, u_pos);
            let norm_b = norm3(bond_vec).max(1e-8);
            let axis_unit = scale3(bond_vec, 1.0 / norm_b);

            let mut d_theta_k = 0.0_f64;
            for &idx in &spec.downstream_indices {
                let arm = sub3(x_int[idx], u_pos);
                let vel = cross3(axis_unit, arm);
                d_theta_k += dot3(vel, g_int[idx]);
            }
            grad_q[6 + k] = d_theta_k;
        }

        grad_q
    }

    /// Computes kinematic lever-arm step preconditioning scales for rotatable bonds:
    /// `scale_k = 1.0 / sqrt(1.0 + max(0, |D_k| - threshold) / denom)`.
    pub fn compute_kinematic_lever_arm_scales(&self, threshold: usize, denom: f64) -> Vec<f64> {
        let d = denom.max(1e-3);
        self.rotatable_bonds
            .iter()
            .map(|spec| {
                let n_down = spec.downstream_indices.len();
                let excess = n_down.saturating_sub(threshold) as f64;
                1.0 / (1.0 + excess / d).sqrt()
            })
            .collect()
    }
}
