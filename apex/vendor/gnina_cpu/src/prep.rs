//! Shared receptor (`.pdb` / `.pdbqt`) and ligand (`.sdf` V2000) preparation,
//! X-Score (`XS`) atom typing, intramolecular pair table, and kinematic Torsion Tree.

use crate::box_json::DockingBox;
use crate::xs::{covalent_radius_z, is_ad_heteroatom_z, AtomXs, NUM_XS_ALL};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct ReceptorAtom {
    pub xyz: [f64; 3],
    pub xs: AtomXs,
}

#[derive(Clone, Copy, Debug)]
pub struct LigandHeavyAtom {
    pub sdf_index: usize,
    pub element: u8,
    pub ref_xyz: [f64; 3],
    pub xs: AtomXs,
    pub segment: usize,
    pub rel_xyz: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct SdfOutputAtom {
    pub segment: usize,
    pub rel_xyz: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct RigidSegment {
    pub parent: Option<usize>,
    /// For `segment > 0`: heavy-atom index in `parent` forming the start of the rotor axis.
    pub axis_from_heavy: usize,
    /// For `segment > 0`: heavy-atom index in `parent` (and origin of `segment`) forming the end of the rotor axis.
    pub pivot_heavy: usize,
    /// Reference origin in input ligand coordinates (`root_centroid` for segment 0, `ref_xyz[pivot_heavy]` for `segment > 0`).
    pub ref_origin: [f64; 3],
    /// Heavy atom indices (`0..n_heavy`) belonging strictly to this rigid segment.
    pub heavy_atoms: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct IntraPair {
    pub a: usize,
    pub b: usize,
    pub native_table_index: usize,
}

#[derive(Clone, Debug)]
pub struct PreparedLigand {
    pub name: String,
    pub num_sdf_atoms: usize,
    pub perceived_polar_h: usize,
    pub heavy_atoms: Vec<LigandHeavyAtom>,
    pub sdf_output_atoms: Vec<SdfOutputAtom>,
    pub segments: Vec<RigidSegment>,
    pub intra_pairs: Vec<IntraPair>,
    pub num_active_torsions: usize,
    pub root_origin_ref: [f64; 3],
    pub gyration_radius: f64,
    pub gnina_v133: bool,
}

/// Configuration of the ligand in `(3 + 4 + M)` state space, with `(6 + M)` tangent space.
#[derive(Clone, Debug)]
pub struct Conf {
    pub position: [f64; 3],
    /// Unit quaternion `[w, x, y, z]`.
    pub orientation: [f64; 4],
    pub torsions: Vec<f64>,
}

impl Conf {
    pub fn reference(lig: &PreparedLigand) -> Self {
        Self {
            position: lig.root_origin_ref,
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![0.0; lig.num_torsions()],
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        6 + self.torsions.len()
    }

    /// Packs `(position, so3_log(orientation), torsions)` into a `(6 + M)` parameter vector
    /// aligned 1-to-1 with the `(6 + M)` derivative vector `(d_pos, d_rot_world, d_torsions)`.
    pub fn to_param_vec(&self, out: &mut Vec<f64>) {
        out.clear();
        out.reserve(self.dim());
        out.extend_from_slice(&self.position);
        let rot = quat_to_rotvec(self.orientation);
        out.extend_from_slice(&rot);
        out.extend_from_slice(&self.torsions);
    }

    /// Applies a `(6 + M)` tangent step `step = [dp_x, dp_y, dp_z, dw_x, dw_y, dw_z, dtheta_0, ...]`.
    pub fn apply_step(&mut self, step: &[f64]) {
        self.position[0] += step[0];
        self.position[1] += step[1];
        self.position[2] += step[2];
        self.orientation = quat_increment_world(self.orientation, [step[3], step[4], step[5]]);
        for (t, &dt) in self.torsions.iter_mut().zip(&step[6..]) {
            *t = wrap_angle(*t + dt);
        }
    }
}

/// Reusable workspace for forward/backward torsion-tree kinematics (zero heap allocation in inner loop).
#[derive(Clone, Debug)]
pub struct TreeScratch {
    pub heavy_xyz: Vec<[f64; 3]>,
    pub atom_forces: Vec<[f64; 3]>,
    pub seg_origins: Vec<[f64; 3]>,
    pub seg_rots: Vec<[[f64; 3]; 3]>,
    pub seg_axes: Vec<[f64; 3]>,
    pub sub_force: Vec<[f64; 3]>,
    pub sub_torque: Vec<[f64; 3]>,
    native_quaternions: Vec<[f32; 4]>,
    pub(crate) native_intra_xyz: Vec<[f32; 3]>,
    pub(crate) native_intra_forces: Vec<[f32; 3]>,
}

impl TreeScratch {
    pub fn new(lig: &PreparedLigand) -> Self {
        let n_h = lig.heavy_atoms.len();
        let n_s = lig.segments.len();
        Self {
            heavy_xyz: vec![[0.0; 3]; n_h],
            atom_forces: vec![[0.0; 3]; n_h],
            seg_origins: vec![[0.0; 3]; n_s],
            seg_rots: vec![[[0.0; 3]; 3]; n_s],
            seg_axes: vec![[0.0, 0.0, 1.0]; n_s],
            sub_force: vec![[0.0; 3]; n_s],
            sub_torque: vec![[0.0; 3]; n_s],
            native_quaternions: vec![[0.0; 4]; n_s],
            native_intra_xyz: vec![[0.0; 3]; n_h],
            native_intra_forces: vec![[0.0; 3]; n_h],
        }
    }
}

impl PreparedLigand {
    #[inline]
    pub fn num_torsions(&self) -> usize {
        self.segments.len().saturating_sub(1)
    }

    /// Computes heavy-atom world coordinates in `scratch.heavy_xyz` for `conf`.
    pub fn forward_kinematics(&self, conf: &Conf, scratch: &mut TreeScratch) {
        if self.gnina_v133 {
            self.forward_native(conf, scratch);
            return;
        }
        scratch.seg_origins[0] = conf.position;
        scratch.seg_rots[0] = quat_to_mat3(conf.orientation);

        for &a_idx in &self.segments[0].heavy_atoms {
            let rel = self.heavy_atoms[a_idx].rel_xyz;
            scratch.heavy_xyz[a_idx] =
                add3(scratch.seg_origins[0], mat3_vec(scratch.seg_rots[0], rel));
        }

        for s in 1..self.segments.len() {
            let seg = &self.segments[s];
            let p = seg.parent.expect("child segment has parent");
            // Both `axis_from_heavy` and `pivot_heavy`: their bond vector is fixed inside parent `p`'s frame!
            // Compute `pivot_pos` and `from_pos` using parent `p`'s rigid transform:
            let pivot_ref = self.heavy_atoms[seg.pivot_heavy].ref_xyz;
            let from_ref = self.heavy_atoms[seg.axis_from_heavy].ref_xyz;
            let p_ref_orig = self.segments[p].ref_origin;

            let pivot_world = add3(
                scratch.seg_origins[p],
                mat3_vec(scratch.seg_rots[p], sub3(pivot_ref, p_ref_orig)),
            );
            let from_world = add3(
                scratch.seg_origins[p],
                mat3_vec(scratch.seg_rots[p], sub3(from_ref, p_ref_orig)),
            );
            let axis = normalize3_or_z(sub3(pivot_world, from_world));
            let theta = conf.torsions[s - 1];
            let rot_local = axis_angle_mat3(axis, theta);
            let rot_s = mat3_mul(rot_local, scratch.seg_rots[p]);

            scratch.seg_origins[s] = pivot_world;
            scratch.seg_axes[s] = axis;
            scratch.seg_rots[s] = rot_s;

            for &a_idx in &seg.heavy_atoms {
                let rel = self.heavy_atoms[a_idx].rel_xyz;
                scratch.heavy_xyz[a_idx] = add3(pivot_world, mat3_vec(rot_s, rel));
            }
        }
    }

    /// Accumulates Cartesian energy gradients `dE / dx_heavy` (`scratch.atom_forces`) into
    /// `(6 + M)` generalized derivatives `grad_out = [dE/dpos(3), dE/drot_world(3), dE/dtheta(M)]`.
    pub fn backward_derivatives(&self, scratch: &mut TreeScratch, grad_out: &mut [f64]) {
        if self.gnina_v133 {
            let (force, torque) = self.native_branch_derivative(0, scratch, grad_out);
            for (target, value) in grad_out.iter_mut().zip(force.into_iter().chain(torque)) {
                *target = value as f64;
            }
            return;
        }
        let n_s = self.segments.len();
        for s in 0..n_s {
            scratch.sub_force[s] = [0.0; 3];
            scratch.sub_torque[s] = [0.0; 3];
        }

        for (i, ha) in self.heavy_atoms.iter().enumerate() {
            let s = ha.segment;
            let f = scratch.atom_forces[i];
            let r = sub3(scratch.heavy_xyz[i], scratch.seg_origins[s]);
            scratch.sub_force[s] = add3(scratch.sub_force[s], f);
            scratch.sub_torque[s] = add3(scratch.sub_torque[s], cross3(r, f));
        }

        for s in (1..n_s).rev() {
            let f_s = scratch.sub_force[s];
            let t_s = scratch.sub_torque[s];
            grad_out[6 + (s - 1)] = dot3(scratch.seg_axes[s], t_s);

            let p = self.segments[s].parent.expect("child segment has parent");
            let lever = sub3(scratch.seg_origins[s], scratch.seg_origins[p]);
            scratch.sub_force[p] = add3(scratch.sub_force[p], f_s);
            scratch.sub_torque[p] = add3(scratch.sub_torque[p], add3(t_s, cross3(lever, f_s)));
        }

        grad_out[0] = scratch.sub_force[0][0];
        grad_out[1] = scratch.sub_force[0][1];
        grad_out[2] = scratch.sub_force[0][2];
        grad_out[3] = scratch.sub_torque[0][0];
        grad_out[4] = scratch.sub_torque[0][1];
        grad_out[5] = scratch.sub_torque[0][2];
    }

    /// Renders all input SDF atoms (`0..num_sdf_atoms`) in **exact original SDF atom order** (`[f32; 3]`).
    /// Must be called after `forward_kinematics(conf, scratch)`.
    pub fn render_original_sdf_coords(&self, scratch: &TreeScratch) -> Vec<[f32; 3]> {
        let mut out = Vec::with_capacity(self.sdf_output_atoms.len());
        for sa in &self.sdf_output_atoms {
            if self.gnina_v133 {
                out.push(apply_native_frame(
                    scratch.seg_origins[sa.segment], scratch.seg_rots[sa.segment], sa.rel_xyz,
                ));
                continue;
            }
            let p = add3(
                scratch.seg_origins[sa.segment],
                mat3_vec(scratch.seg_rots[sa.segment], sa.rel_xyz),
            );
            out.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        }
        out
    }

    fn forward_native(&self, conf: &Conf, scratch: &mut TreeScratch) {
        scratch.seg_origins[0] = conf.position.map(|x| x as f32 as f64);
        scratch.native_quaternions[0] = conf.orientation.map(|x| x as f32);
        for (index, seg) in self.segments.iter().enumerate() {
            if let Some(parent) = seg.parent {
                let origin_shift = ligand_local(seg.ref_origin, self.segments[parent].ref_origin, true);
                let axis_ref = ligand_local(
                    seg.ref_origin, self.heavy_atoms[seg.axis_from_heavy].ref_xyz, true,
                ).map(|x| x as f32);
                let norm = dot_native(axis_ref, axis_ref).sqrt();
                let axis_ref = axis_ref.map(|x| (1.0 / norm) * x);
                let axis = rotate_native(scratch.seg_rots[parent], axis_ref);
                scratch.seg_origins[index] = apply_native_frame(
                    scratch.seg_origins[parent], scratch.seg_rots[parent], origin_shift,
                ).map(|x| x as f64);
                scratch.seg_axes[index] = axis.map(|x| x as f64);
                let angle = conf.torsions[index - 1] as f32 / 2.0;
                let (sine, cosine) = crate::native_math::sin_cos(angle);
                let increment = [cosine, sine * axis[0], sine * axis[1], sine * axis[2]];
                let mut q = multiply_native_quaternion(increment, scratch.native_quaternions[parent]);
                let norm2 = (q[0] * q[0] + q[1] * q[1]) + q[2] * q[2] + q[3] * q[3];
                if (norm2 - 1.0).abs() >= 1e-6 {
                    let scale = 1.0 / norm2.sqrt();
                    for value in &mut q { *value *= scale; }
                }
                scratch.native_quaternions[index] = q;
            }
            scratch.seg_rots[index] = native_matrix(scratch.native_quaternions[index]);
            for &atom in &seg.heavy_atoms {
                scratch.heavy_xyz[atom] = apply_native_frame(
                    scratch.seg_origins[index], scratch.seg_rots[index], self.heavy_atoms[atom].rel_xyz,
                ).map(|x| x as f64);
            }
        }
    }

    fn native_branch_derivative(
        &self, index: usize, scratch: &TreeScratch, grad: &mut [f64],
    ) -> ([f32; 3], [f32; 3]) {
        let mut force = [0.0f32; 3];
        let mut torque = [0.0f32; 3];
        let origin = scratch.seg_origins[index];
        for &atom in &self.segments[index].heavy_atoms {
            let f = scratch.atom_forces[atom].map(|x| x as f32);
            let lever = ligand_local(scratch.heavy_xyz[atom], origin, true).map(|x| x as f32);
            let t = cross_native(lever, f);
            for j in 0..3 {
                force[j] += f[j];
                torque[j] += t[j];
            }
        }
        for (child, _) in self.segments.iter().enumerate().skip(index + 1)
            .filter(|(_, s)| s.parent == Some(index))
        {
            let (f, t) = self.native_branch_derivative(child, scratch, grad);
            let lever = ligand_local(scratch.seg_origins[child], origin, true).map(|x| x as f32);
            let lever_torque = cross_native(lever, f);
            for j in 0..3 {
                force[j] += f[j];
                torque[j] += lever_torque[j] + t[j];
            }
        }
        if index != 0 {
            grad[5 + index] = dot_native(torque, scratch.seg_axes[index].map(|x| x as f32)) as f64;
        }
        (force, torque)
    }
}

#[inline]
fn dot_native(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross_native(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn rotate_native(matrix: [[f64; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| dot_native(row.map(|x| x as f32), v))
}

fn apply_native_frame(origin: [f64; 3], matrix: [[f64; 3]; 3], point: [f64; 3]) -> [f32; 3] {
    let r = rotate_native(matrix, point.map(|x| x as f32));
    std::array::from_fn(|i| origin[i] as f32 + r[i])
}

pub(crate) fn multiply_native_quaternion([a, b, c, d]: [f32; 4], [p, q, r, s]: [f32; 4]) -> [f32; 4] {
    [a * p - b * q - c * r - d * s,
     a * q + b * p + c * s - d * r,
     a * r - b * s + c * p + d * q,
     a * s + b * r - c * q + d * p]
}

fn native_matrix([a, b, c, d]: [f32; 4]) -> [[f64; 3]; 3] {
    let (aa, bb, cc, dd) = (a * a, b * b, c * c, d * d);
    let (ab, ac, ad, bc, bd, cd) = (a * b, a * c, a * d, b * c, b * d, c * d);
    [
        [aa + bb - cc - dd, 2.0 * (-ad + bc), 2.0 * (ac + bd)],
        [2.0 * (ad + bc), aa - bb + cc - dd, 2.0 * (-ab + cd)],
        [2.0 * (-ac + bd), 2.0 * (ab + cd), aa - bb - cc + dd],
    ].map(|row| row.map(|x| x as f64))
}

// ============================================================================
// Math helpers
// ============================================================================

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
pub fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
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
pub fn normalize3_or_z(v: [f64; 3]) -> [f64; 3] {
    let n2 = dot3(v, v);
    if n2 > 1e-24 {
        let inv = 1.0 / n2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    (angle + PI).rem_euclid(TAU) - PI
}

#[inline]
pub fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[inline]
pub fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub fn quat_normalize(mut q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-30 {
        let inv = 1.0 / n2.sqrt();
        for c in &mut q {
            *c *= inv;
        }
        // Canonical hemisphere `w >= 0` so `quat_to_rotvec` is continuous without antipodal sign flips.
        if q[0] < 0.0 {
            for c in &mut q {
                *c = -*c;
            }
        }
        q
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[inline]
pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Applies incremental world-frame axis-angle rotation `omega` (`quaternion_increment` in Vina).
#[inline]
pub fn quat_increment_world(q: [f64; 4], omega: [f64; 3]) -> [f64; 4] {
    let angle = dot3(omega, omega).sqrt();
    if angle < 1e-12 {
        let dq = [1.0, 0.5 * omega[0], 0.5 * omega[1], 0.5 * omega[2]];
        return quat_normalize(quat_mul(dq, q));
    }
    let half = 0.5 * angle;
    let s = half.sin() / angle;
    let dq = [half.cos(), omega[0] * s, omega[1] * s, omega[2] * s];
    quat_normalize(quat_mul(dq, q))
}

#[inline]
pub fn quat_to_rotvec(q_in: [f64; 4]) -> [f64; 3] {
    let q = quat_normalize(q_in);
    let v_norm = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if v_norm < 1e-12 {
        return [2.0 * q[1], 2.0 * q[2], 2.0 * q[3]];
    }
    let angle = 2.0 * v_norm.atan2(q[0]);
    let scale = angle / v_norm;
    [q[1] * scale, q[2] * scale, q[3] * scale]
}

#[inline]
pub fn quat_to_mat3(q_in: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = quat_normalize(q_in);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[inline]
pub fn axis_angle_mat3(axis: [f64; 3], theta: f64) -> [[f64; 3]; 3] {
    let [ux, uy, uz] = axis;
    let (s, c) = theta.sin_cos();
    let one_c = 1.0 - c;
    [
        [
            c + ux * ux * one_c,
            ux * uy * one_c - uz * s,
            ux * uz * one_c + uy * s,
        ],
        [
            uy * ux * one_c + uz * s,
            c + uy * uy * one_c,
            uy * uz * one_c - ux * s,
        ],
        [
            uz * ux * one_c - uy * s,
            uz * uy * one_c + ux * s,
            c + uz * uz * one_c,
        ],
    ]
}

// ============================================================================
// Receptor Preparation (.pdb and .pdbqt)
// ============================================================================

#[derive(Clone, Debug)]
struct RawRecAtom {
    xyz: [f64; 3],
    z: u8,
    formal_charge: i8,
    is_hetatm: bool,
    atom_name: String,
    res_name: String,
    res_idx: usize,
    pdbqt_type: Option<String>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ResKey {
    is_hetatm: bool,
    chain_id: char,
    res_seq: i32,
    i_code: char,
    res_name: String,
}

pub fn load_receptor_pocket(path: &Path, dbox: Option<&DockingBox>) -> Result<Vec<ReceptorAtom>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read receptor {}: {e}", path.display()))?;
    let is_pdbqt = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("pdbqt"))
        .unwrap_or(false);
    parse_receptor_str(&text, is_pdbqt, dbox).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_receptor_str(
    text: &str,
    is_pdbqt: bool,
    dbox: Option<&DockingBox>,
) -> Result<Vec<ReceptorAtom>, String> {
    let raw_atoms = parse_raw_receptor_atoms(text, is_pdbqt)?;
    if raw_atoms.is_empty() {
        return Err("no supported receptor atoms found".to_string());
    }

    // Spatial filter before bond perception: keep atoms within `box +/- 13.5 A` so covalent neighbors
    // of all atoms within `box +/- 10.5 A` (`8.0 A` Vina cutoff + `2.5 A` grid margin) are intact.
    let kept_raw: Vec<RawRecAtom> = if let Some(b) = dbox {
        let lo = b.min_corner();
        let hi = b.max_corner();
        let pad_bond = 14.0;
        raw_atoms
            .into_iter()
            .filter(|a| {
                a.xyz[0] >= lo[0] - pad_bond
                    && a.xyz[0] <= hi[0] + pad_bond
                    && a.xyz[1] >= lo[1] - pad_bond
                    && a.xyz[1] <= hi[1] + pad_bond
                    && a.xyz[2] >= lo[2] - pad_bond
                    && a.xyz[2] <= hi[2] + pad_bond
            })
            .collect()
    } else {
        raw_atoms
    };

    if kept_raw.is_empty() {
        return Err("no receptor atoms within search box cutoff".to_string());
    }

    let adj = assign_smina_covalent_bonds(&kept_raw);
    let max_res = kept_raw.iter().map(|a| a.res_idx + 1).max().unwrap_or(0);
    let mut res_has_explicit_h = vec![false; max_res];
    for a in &kept_raw {
        if a.z == 1 {
            res_has_explicit_h[a.res_idx] = true;
        }
    }

    let (box_lo, box_hi) = if let Some(b) = dbox {
        let lo = b.min_corner();
        let hi = b.max_corner();
        let pad = 11.0;
        (
            [lo[0] - pad, lo[1] - pad, lo[2] - pad],
            [hi[0] + pad, hi[1] + pad, hi[2] + pad],
        )
    } else {
        ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3])
    };

    let mut out = Vec::with_capacity(kept_raw.len());
    for (i, a) in kept_raw.iter().enumerate() {
        if a.z == 1 {
            continue;
        }
        if a.xyz[0] < box_lo[0]
            || a.xyz[0] > box_hi[0]
            || a.xyz[1] < box_lo[1]
            || a.xyz[1] > box_hi[1]
            || a.xyz[2] < box_lo[2]
            || a.xyz[2] > box_hi[2]
        {
            continue;
        }
        let xs = classify_receptor_heavy_atom(
            a,
            &kept_raw,
            &adj[i],
            &adj,
            res_has_explicit_h[a.res_idx],
        );
        out.push(ReceptorAtom { xyz: a.xyz, xs });
    }

    if out.is_empty() {
        return Err("no heavy receptor atoms near search box".to_string());
    }
    Ok(out)
}

fn parse_raw_receptor_atoms(text: &str, is_pdbqt: bool) -> Result<Vec<RawRecAtom>, String> {
    let mut atoms = Vec::new();
    let mut in_model = false;
    let mut saw_model = false;
    let mut res_map: HashMap<ResKey, usize> = HashMap::new();
    let mut res_selected_alt: Vec<Option<char>> = Vec::new();
    let mut res_seen_names: Vec<Vec<String>> = Vec::new();
    let mut last_res: Option<(ResKey, usize)> = None;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.starts_with("MODEL") && (line.len() == 5 || line.as_bytes()[5].is_ascii_whitespace())
        {
            if saw_model && !atoms.is_empty() {
                break;
            }
            in_model = true;
            saw_model = true;
            continue;
        }
        if line.starts_with("ENDMDL") {
            if in_model {
                break;
            }
            continue;
        }
        if line == "END" || line.starts_with("END   ") {
            if !atoms.is_empty() {
                break;
            }
            continue;
        }

        let is_atom = line.starts_with("ATOM  ");
        let is_hetatm = !is_atom && line.starts_with("HETATM");
        if !is_atom && !is_hetatm {
            continue;
        }
        if line.len() < 54 || !line.is_ascii() {
            return Err(format!("malformed PDB/PDBQT line {}", line_no + 1));
        }

        let atom_name_raw = &line[12..16];
        let atom_name = atom_name_raw.trim().to_ascii_uppercase();
        let alt_loc = line.as_bytes()[16] as char;
        let res_name = line[17..20].trim().to_ascii_uppercase();
        let chain_id = line.as_bytes()[21] as char;
        let res_seq = line[22..26].trim().parse::<i32>().unwrap_or(0);
        let i_code = line.as_bytes()[26] as char;

        let key = ResKey {
            is_hetatm,
            chain_id,
            res_seq,
            i_code,
            res_name: res_name.clone(),
        };
        let res_idx = match &last_res {
            Some((k, idx)) if k == &key => *idx,
            _ => {
                let idx = if let Some(&ex) = res_map.get(&key) {
                    ex
                } else {
                    let next = res_selected_alt.len();
                    res_map.insert(key.clone(), next);
                    res_selected_alt.push(None);
                    res_seen_names.push(Vec::new());
                    next
                };
                last_res = Some((key, idx));
                idx
            }
        };

        if alt_loc != ' ' {
            match res_selected_alt[res_idx] {
                None => res_selected_alt[res_idx] = Some(alt_loc),
                Some(sel) if sel == alt_loc => {}
                Some(_) => continue,
            }
            if res_seen_names[res_idx].iter().any(|n| n == &atom_name) {
                continue;
            }
        } else if res_selected_alt[res_idx].is_some()
            && res_seen_names[res_idx].iter().any(|n| n == &atom_name)
        {
            continue;
        }
        if !atom_name.is_empty() {
            res_seen_names[res_idx].push(atom_name.clone());
        }

        let x = line[30..38]
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("bad X coordinate on line {}", line_no + 1))?;
        let y = line[38..46]
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("bad Y coordinate on line {}", line_no + 1))?;
        let zc = line[46..54]
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("bad Z coordinate on line {}", line_no + 1))?;
        if !x.is_finite() || !y.is_finite() || !zc.is_finite() {
            return Err(format!("non-finite coordinate on line {}", line_no + 1));
        }

        if is_pdbqt {
            let ad_type = if line.len() > 76 {
                line[76..].split_whitespace().last().unwrap_or("")
            } else {
                ""
            };
            let Some(z) = pdbqt_type_to_z(ad_type, atom_name_raw, &res_name, is_hetatm) else {
                continue;
            };
            // Non-polar H (`H` as opposed to `HD`) in PDBQT does not donate H-bonds; skip `H`, keep `HD` as `z = 1`.
            if z == 1 && !ad_type.eq_ignore_ascii_case("HD") {
                continue;
            }
            atoms.push(RawRecAtom {
                xyz: [x, y, zc],
                z,
                formal_charge: 0,
                is_hetatm,
                atom_name,
                res_name,
                res_idx,
                pdbqt_type: Some(if ad_type == "Na" { ad_type.to_owned() } else { ad_type.to_ascii_uppercase() }),
            });
        } else {
            let elem_col = if line.len() >= 78 {
                line[76..78].trim()
            } else if line.len() > 76 {
                line[76..].trim()
            } else {
                ""
            };
            let chg_col = if line.len() >= 80 {
                line[78..80].trim()
            } else if line.len() > 78 {
                line[78..].trim()
            } else {
                ""
            };
            let formal_charge = parse_pdb_charge(chg_col, elem_col);
            let Some(z) = resolve_pdb_element(elem_col, atom_name_raw, &res_name, is_hetatm) else {
                continue;
            };
            atoms.push(RawRecAtom {
                xyz: [x, y, zc],
                z,
                formal_charge,
                is_hetatm,
                atom_name,
                res_name,
                res_idx,
                pdbqt_type: None,
            });
        }
    }
    Ok(atoms)
}

fn pdbqt_type_to_z(ad: &str, atom_name_raw: &str, res_name: &str, is_hetatm: bool) -> Option<u8> {
    // The case-sensitive elemental name Na is a metal, whereas NA is an acceptor nitrogen.
    if ad == "Na" { return Some(11); }
    match ad.to_ascii_uppercase().as_str() {
        "H" | "HD" | "HS" => Some(1),
        "C" | "A" => Some(6),
        "N" | "NA" | "NS" => Some(7),
        "OA" | "OS" | "O" => Some(8),
        "F" => Some(9),
        "MG" => Some(12),
        "P" => Some(15),
        "S" | "SA" => Some(16),
        "CL" => Some(17),
        "CA" => Some(20),
        "MN" => Some(25),
        "FE" => Some(26),
        "ZN" => Some(30),
        "BR" => Some(35),
        "I" => Some(53),
        "B" => Some(5),
        "" => resolve_pdb_element("", atom_name_raw, res_name, is_hetatm),
        other => symbol_to_z(other),
    }
}

fn parse_pdb_charge(chg_col: &str, elem_col: &str) -> i8 {
    let s = chg_col.trim();
    if !s.is_empty() {
        let b = s.as_bytes();
        if b.len() == 2 {
            if b[1] == b'-' && b[0].is_ascii_digit() {
                return -((b[0] - b'0') as i8);
            }
            if b[1] == b'+' && b[0].is_ascii_digit() {
                return (b[0] - b'0') as i8;
            }
            if b[0] == b'-' && b[1].is_ascii_digit() {
                return -((b[1] - b'0') as i8);
            }
            if b[0] == b'+' && b[1].is_ascii_digit() {
                return (b[1] - b'0') as i8;
            }
        } else if b.len() == 1 {
            if b[0] == b'-' {
                return -1;
            }
            if b[0] == b'+' {
                return 1;
            }
        }
    }
    if elem_col.ends_with('-') {
        return -1;
    }
    if elem_col.ends_with('+') {
        return 1;
    }
    0
}

fn resolve_pdb_element(
    elem_col: &str,
    atom_name_raw: &str,
    res_name: &str,
    is_hetatm: bool,
) -> Option<u8> {
    if !elem_col.is_empty() {
        let sym: String = elem_col
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if let Some(z) = symbol_to_z(&sym) {
            return Some(z);
        }
    }
    let trimmed = atom_name_raw.trim().to_ascii_uppercase();
    if trimmed.is_empty()
        || matches!(
            trimmed.as_str(),
            "LP" | "EP" | "XX" | "X" | "Q" | "DU" | "M"
        )
    {
        return None;
    }
    let b = atom_name_raw.as_bytes();
    let first = b[0] as char;
    if is_hetatm {
        let alpha: String = trimmed
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect();
        if alpha == res_name && alpha.len() == 2 {
            if let Some(z) = symbol_to_z(&alpha) {
                return Some(z);
            }
        }
        if res_name == "MSE" && alpha == "SE" {
            return Some(16);
        }
    }
    if first == ' ' || first.is_ascii_digit() {
        let s = (b[1] as char).to_ascii_uppercase().to_string();
        return symbol_to_z(&s);
    }
    let c0 = first.to_ascii_uppercase();
    if (c0 == 'H' || c0 == 'D') && is_standard_bio_res(res_name) {
        return Some(1);
    }
    let two: String = atom_name_raw
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .take(2)
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if two.len() == 2 {
        if let Some(z) = symbol_to_z(&two) {
            return Some(z);
        }
    }
    symbol_to_z(&c0.to_string())
}

pub fn symbol_to_z(sym: &str) -> Option<u8> {
    match sym.trim().to_ascii_uppercase().as_str() {
        "H" | "D" | "T" => Some(1),
        "B" => Some(5),
        "C" => Some(6),
        "N" => Some(7),
        "O" => Some(8),
        "F" => Some(9),
        "NA" => Some(11),
        "MG" => Some(12),
        "P" => Some(15),
        "S" | "SE" => Some(16),
        "CL" => Some(17),
        "K" => Some(19),
        "CA" => Some(20),
        "MN" => Some(25),
        "FE" => Some(26),
        "CO" => Some(27),
        "NI" => Some(28),
        "CU" => Some(29),
        "ZN" => Some(30),
        "BR" => Some(35),
        "CD" => Some(48),
        "I" => Some(53),
        // Other metals mapped to generic metal (z = 254 sentinel -> MetD)
        "LI" | "RB" | "CS" | "BE" | "SR" | "BA" | "SC" | "TI" | "V" | "CR" | "GA" | "GE"
        | "AS" | "Y" | "ZR" | "NB" | "MO" | "TC" | "RU" | "RH" | "PD" | "AG" | "IN" | "SN"
        | "SB" | "LA" | "CE" | "PR" | "ND" | "SM" | "EU" | "GD" | "TB" | "DY" | "HO" | "ER"
        | "TM" | "YB" | "LU" | "HF" | "TA" | "W" | "RE" | "OS" | "IR" | "PT" | "AU" | "HG"
        | "TL" | "PB" | "BI" | "U" => Some(30),
        _ => None,
    }
}

fn is_standard_bio_res(res: &str) -> bool {
    matches!(
        res,
        "ALA"
            | "ARG"
            | "ASN"
            | "ASP"
            | "ASH"
            | "CYS"
            | "CYX"
            | "CYM"
            | "GLN"
            | "GLU"
            | "GLH"
            | "GLY"
            | "HIS"
            | "HID"
            | "HIE"
            | "HIP"
            | "HSD"
            | "HSE"
            | "HSP"
            | "ILE"
            | "LEU"
            | "LYS"
            | "LYN"
            | "MET"
            | "MSE"
            | "PHE"
            | "PRO"
            | "SER"
            | "THR"
            | "TRP"
            | "TYR"
            | "VAL"
            | "PTR"
            | "SEP"
            | "TPO"
            | "ACE"
            | "NME"
            | "HOH"
            | "WAT"
            | "DOD"
            | "A"
            | "C"
            | "G"
            | "U"
            | "DA"
            | "DC"
            | "DG"
            | "DT"
    )
}

/// Exact reproduction of Vina / smina `model::assign_bonds` + `atom_exists_between` (`1.1 * (r_i + r_j)`).
fn assign_smina_covalent_bonds(atoms: &[RawRecAtom]) -> Vec<Vec<usize>> {
    const CELL: f64 = 4.2;
    let n = atoms.len();
    let mut adj = vec![Vec::new(); n];
    let inv_cell = 1.0 / CELL;
    let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n / 4 + 1);
    let mut atom_cells = Vec::with_capacity(n);
    for (idx, a) in atoms.iter().enumerate() {
        let c = (
            (a.xyz[0] * inv_cell).floor() as i32,
            (a.xyz[1] * inv_cell).floor() as i32,
            (a.xyz[2] * inv_cell).floor() as i32,
        );
        atom_cells.push(c);
        cells.entry(c).or_default().push(idx);
    }

    let mut cand_heavy = Vec::with_capacity(32);
    for i in 0..n {
        let (cx, cy, cz) = atom_cells[i];
        let ri = covalent_radius_z(atoms[i].z);
        cand_heavy.clear();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(b) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &k in b {
                            if atoms[k].z != 1 {
                                cand_heavy.push(k);
                            }
                        }
                    }
                }
            }
        }
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(b) = cells.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &j in b {
                        if j <= i {
                            continue;
                        }
                        // Non-polar C-H hydrogens in raw PDB do not donate H-bonds; still bond them to C so C-H isn't bonded to O/N!
                        let cutoff = 1.1 * (ri + covalent_radius_z(atoms[j].z));
                        let d2 = dist_sq3(atoms[i].xyz, atoms[j].xyz);
                        if d2 >= cutoff * cutoff {
                            continue;
                        }
                        let mut blocked = false;
                        for &c in &cand_heavy {
                            if c == i || c == j {
                                continue;
                            }
                            if dist_sq3(atoms[i].xyz, atoms[c].xyz) < d2
                                && dist_sq3(atoms[j].xyz, atoms[c].xyz) < d2
                            {
                                blocked = true;
                                break;
                            }
                        }
                        if !blocked {
                            adj[i].push(j);
                            adj[j].push(i);
                        }
                    }
                }
            }
        }
    }
    adj
}

fn classify_receptor_heavy_atom(
    atom: &RawRecAtom,
    atoms: &[RawRecAtom],
    nbrs: &[usize],
    adj: &[Vec<usize>],
    res_has_explicit_h: bool,
) -> AtomXs {
    if let Some(ref ad) = atom.pdbqt_type {
        let bonded_hd = nbrs.iter().any(|&j| atoms[j].z == 1);
        let bonded_het = nbrs.iter().any(|&j| is_ad_heteroatom_z(atoms[j].z));
        return match ad.as_str() {
            "C" | "A" => {
                if bonded_het {
                    AtomXs::CP
                } else {
                    AtomXs::CH
                }
            }
            "NA" | "NS" => {
                if bonded_hd {
                    AtomXs::NDA
                } else {
                    AtomXs::NA
                }
            }
            "N" => {
                if bonded_hd {
                    AtomXs::ND
                } else {
                    AtomXs::NP
                }
            }
            "OA" | "OS" => {
                if bonded_hd {
                    AtomXs::ODA
                } else {
                    AtomXs::OA
                }
            }
            "O" => {
                if bonded_hd {
                    AtomXs::OD
                } else {
                    AtomXs::OP
                }
            }
            "S" | "SA" => AtomXs::SP,
            "P" => AtomXs::P,
            "F" => AtomXs::FH,
            "CL" => AtomXs::ClH,
            "BR" => AtomXs::BrH,
            "I" => AtomXs::IH,
            "B" => AtomXs::BH,
            _ => AtomXs::MetD,
        };
    }

    match atom.z {
        6 => {
            if nbrs.iter().any(|&j| is_ad_heteroatom_z(atoms[j].z)) {
                AtomXs::CP
            } else {
                AtomXs::CH
            }
        }
        7 => {
            let donor = rec_nitrogen_is_donor(atom, atoms, nbrs, res_has_explicit_h);
            let acceptor = rec_nitrogen_is_acceptor(atom, atoms, nbrs, donor);
            match (donor, acceptor) {
                (false, false) => AtomXs::NP,
                (true, false) => AtomXs::ND,
                (false, true) => AtomXs::NA,
                (true, true) => AtomXs::NDA,
            }
        }
        8 => {
            if rec_oxygen_is_donor(atom, atoms, nbrs, adj) {
                AtomXs::ODA
            } else {
                AtomXs::OA
            }
        }
        9 => AtomXs::FH,
        15 => AtomXs::P,
        16 => AtomXs::SP,
        17 => AtomXs::ClH,
        35 => AtomXs::BrH,
        53 => AtomXs::IH,
        5 => AtomXs::BH,
        _ => AtomXs::MetD,
    }
}

fn rec_nitrogen_is_donor(
    atom: &RawRecAtom,
    atoms: &[RawRecAtom],
    nbrs: &[usize],
    res_has_explicit_h: bool,
) -> bool {
    if nbrs.iter().any(|&j| atoms[j].z == 1) {
        return true;
    }
    let heavy_deg = nbrs.iter().filter(|&&j| atoms[j].z != 1).count();
    let res = atom.res_name.as_str();
    let name = atom.atom_name.as_str();

    if !atom.is_hetatm && name == "N" {
        return !(res == "PRO" && heavy_deg >= 3);
    }
    if !atom.is_hetatm {
        match (res, name) {
            ("LYS", "NZ")
            | ("ARG", "NE" | "NH1" | "NH2")
            | ("ASN", "ND2")
            | ("GLN", "NE2")
            | ("TRP", "NE1") => return true,
            ("HIS" | "HID" | "HIP" | "HSD" | "HSP", "ND1")
            | ("HIE" | "HIP" | "HSE" | "HSP", "NE2") => return true,
            ("HIE" | "HSE", "ND1") | ("HIS" | "HID" | "HSD", "NE2") => return false,
            _ => {}
        }
    }
    match (res, name) {
        ("A" | "DA" | "ADE", "N6")
        | ("G" | "DG" | "GUA", "N1" | "N2")
        | ("C" | "DC" | "CYT", "N4")
        | ("U" | "DU" | "URA" | "T" | "DT" | "THY", "N3") => return true,
        (
            "A" | "DA" | "ADE" | "G" | "DG" | "GUA" | "C" | "DC" | "CYT" | "U" | "DU" | "URA"
            | "T" | "DT" | "THY",
            _,
        ) => return false,
        _ => {}
    }
    if atom.formal_charge < 0 || res_has_explicit_h {
        return false;
    }
    if heavy_deg == 0 {
        return true;
    }
    if heavy_deg == 1 {
        let j = *nbrs.iter().find(|&&k| atoms[k].z != 1).unwrap();
        return dist_sq3(atom.xyz, atoms[j].xyz).sqrt() >= 1.22;
    }
    false
}

fn rec_nitrogen_is_acceptor(
    atom: &RawRecAtom,
    atoms: &[RawRecAtom],
    nbrs: &[usize],
    is_donor: bool,
) -> bool {
    let res = atom.res_name.as_str();
    let name = atom.atom_name.as_str();
    if !atom.is_hetatm {
        // Unprotonated histidine ring imine nitrogen (`=N-`) is `NA` in the reference X-Score typing.
        if matches!(res, "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP")
            && matches!(name, "ND1" | "NE2")
        {
            return !is_donor;
        }
        // N-terminal primary amine (`N` with neutral sp3 lone pair) is rarely `NA` unless unprotonated; peptide/sidechain amides/Arg/Lys/Trp are `N` (`!acceptor`).
        return false;
    }
    // Nucleic acid ring imines (`N1, N3, N7` without H):
    if matches!(
        (res, name),
        ("A" | "DA" | "ADE", "N1" | "N3" | "N7")
            | ("G" | "DG" | "GUA", "N3" | "N7")
            | ("C" | "DC" | "CYT", "N3")
    ) {
        return !is_donor;
    }
    if atom.formal_charge > 0 {
        return false;
    }
    let heavy_deg = nbrs.iter().filter(|&&j| atoms[j].z != 1).count();
    let h_deg = nbrs.len() - heavy_deg;
    let tot_deg = heavy_deg + h_deg;
    if tot_deg == 1 && !is_donor {
        return true; // nitrile C#N
    }
    if tot_deg == 2 && !is_donor {
        return true; // unprotonated pyridine/imine =N-
    }
    false
}

fn rec_oxygen_is_donor(atom: &RawRecAtom, atoms: &[RawRecAtom], nbrs: &[usize], adj: &[Vec<usize>]) -> bool {
    if nbrs.iter().any(|&j| atoms[j].z == 1) {
        return true;
    }
    if atom.formal_charge < 0 {
        return false;
    }
    if matches!(atom.res_name.as_str(), "HOH" | "WAT" | "DOD") {
        return true;
    }
    let default = (!atom.is_hetatm)
        .then(|| carbon_pdb_typing::standard_residue_oxygen_donor(&atom.res_name, &atom.atom_name))
        .flatten();
    if default == Some(false) {
        return false;
    }
    let neutral_pair = (!atom.is_hetatm)
        .then(|| carbon_pdb_typing::neutral_acid_partner(&atom.res_name, &atom.atom_name))
        .flatten();
    let heavy_nbrs: Vec<usize> = nbrs.iter().copied().filter(|&j| atoms[j].z != 1).collect();
    if heavy_nbrs.is_empty() {
        return neutral_pair.is_none();
    }
    if heavy_nbrs.len() >= 2 {
        return false;
    }
    if default == Some(true) {
        return true;
    }
    let carbon_idx = heavy_nbrs[0];
    let partner = &atoms[carbon_idx];
    if let Some(other_name) = neutral_pair {
        if partner.z != 6 || partner.res_idx != atom.res_idx {
            return false;
        }
        return adj[carbon_idx].iter().copied().find(|&j| {
            let other = &atoms[j];
            other.z == 8 && other.res_idx == atom.res_idx && other.atom_name == other_name
        }).is_some_and(|j| {
            carbon_pdb_typing::inferred_acid_hydroxyl(
                dist_sq3(atom.xyz, partner.xyz),
                dist_sq3(atoms[j].xyz, partner.xyz),
                adj[j].iter().any(|&k| atoms[k].z == 1),
                atoms[j].formal_charge < 0,
            )
        });
    }
    let d = dist_sq3(atom.xyz, partner.xyz).sqrt();
    match partner.z {
        6 => d >= 1.31,
        15 => d >= 1.53,
        16 => d >= 1.52,
        _ => false,
    }
}

// ============================================================================
// Ligand SDF V2000 Preparation + Torsion Tree Construction
// ============================================================================

#[derive(Clone, Debug)]
struct SdfAtom {
    z: u8,
    xyz: [f64; 3],
    charge: i32,
}

#[derive(Clone, Copy, Debug)]
struct SdfBond {
    a: usize,
    b: usize,
    order: u8,
    is_aromatic: bool,
}

pub fn load_ligand_sdf(path: &Path) -> Result<PreparedLigand, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read ligand SDF {}: {e}", path.display()))?;
    parse_single_ligand_sdf(&text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn load_ligand_sdf_v133(path: &Path) -> Result<PreparedLigand, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read ligand SDF {}: {e}", path.display()))?;
    parse_ligand_sdf(&text, true).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_single_ligand_sdf(raw: &str) -> Result<PreparedLigand, String> {
    parse_ligand_sdf(raw, false)
}

fn parse_ligand_sdf(raw: &str, gnina_v133: bool) -> Result<PreparedLigand, String> {
    let text = raw
        .strip_prefix('\u{feff}')
        .unwrap_or(raw)
        .replace("\r\n", "\n");
    let all_lines: Vec<&str> = text.split('\n').collect();
    let rec_end = all_lines
        .iter()
        .position(|l| l.trim_end() == "$$$$")
        .unwrap_or(all_lines.len());

    if all_lines[rec_end.saturating_add(1).min(all_lines.len())..]
        .iter()
        .any(|l| !l.trim().is_empty())
    {
        return Err("ligand SDF contains multiple records; expected a single molecule".to_string());
    }

    let lines = &all_lines[..rec_end];
    if lines.len() < 4 {
        return Err("truncated SDF header".to_string());
    }
    let name = lines[0].trim().to_string();
    let counts = lines[3];
    if counts.contains("V3000") {
        // Full-precision coordinates and explicit hydrogens are kept exactly as written.
        let (sdf_atoms, mut sdf_bonds) = parse_v3000_ctab(&lines[4..])?;
        if sdf_bonds.iter().any(|b| b.is_aromatic) {
            kekulize_bond_type_4(&sdf_atoms, &mut sdf_bonds);
        }
        return build_prepared_ligand(name, &sdf_atoms, &sdf_bonds, gnina_v133);
    }
    if !counts.contains("V2000") && counts.len() < 6 {
        return Err("missing SDF V2000 counts line".to_string());
    }

    let na = counts
        .get(0..3)
        .ok_or("short SDF counts line")?
        .trim()
        .parse::<usize>()
        .map_err(|_| "invalid SDF atom count")?;
    let nb = counts
        .get(3..6)
        .ok_or("short SDF counts line")?
        .trim()
        .parse::<usize>()
        .map_err(|_| "invalid SDF bond count")?;
    if na == 0 {
        return Err("ligand SDF has 0 atoms".to_string());
    }
    if lines.len() < 4 + na + nb {
        return Err("truncated SDF atom or bond block".to_string());
    }

    let mut sdf_atoms = Vec::with_capacity(na);
    for k in 0..na {
        let l = lines[4 + k];
        if l.len() < 34 || !l.is_ascii() {
            return Err(format!("short or non-ASCII SDF atom line {}", k + 1));
        }
        let x = l[0..10]
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("bad X on SDF atom {}", k + 1))?;
        let y = l[10..20]
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("bad Y on SDF atom {}", k + 1))?;
        let zc = l[20..30]
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("bad Z on SDF atom {}", k + 1))?;
        if !x.is_finite() || !y.is_finite() || !zc.is_finite() {
            return Err(format!("non-finite coordinate on SDF atom {}", k + 1));
        }
        let sym = l[31..34].trim();
        let z = symbol_to_z(sym)
            .ok_or_else(|| format!("unsupported ligand element symbol {sym:?} on atom {}", k + 1))?;
        let chg_code = l
            .get(36..39)
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(0);
        let charge = match chg_code {
            1 => 3,
            2 => 2,
            3 => 1,
            5 => -1,
            6 => -2,
            7 => -3,
            _ => 0,
        };
        sdf_atoms.push(SdfAtom {
            z,
            xyz: [x, y, zc],
            charge,
        });
    }

    let mut sdf_bonds = Vec::with_capacity(nb);
    let mut has_arom_bond4 = false;
    for k in 0..nb {
        let l = lines[4 + na + k];
        if l.len() < 9 || !l.is_ascii() {
            return Err(format!("short SDF bond line {}", k + 1));
        }
        let a = l[0..3]
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("bad bond atom 1 on bond {}", k + 1))?;
        let b = l[3..6]
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("bad bond atom 2 on bond {}", k + 1))?;
        let order_raw = l[6..9]
            .trim()
            .parse::<u8>()
            .map_err(|_| format!("bad bond order on bond {}", k + 1))?;
        if a == 0 || b == 0 || a > na || b > na || a == b {
            return Err(format!("SDF bond {} atom index out of range", k + 1));
        }
        if !(1..=4).contains(&order_raw) {
            return Err(format!(
                "unsupported SDF bond type {} on bond {}",
                order_raw,
                k + 1
            ));
        }
        if order_raw == 4 {
            has_arom_bond4 = true;
        }
        sdf_bonds.push(SdfBond {
            a: a - 1,
            b: b - 1,
            order: if order_raw == 4 { 1 } else { order_raw },
            is_aromatic: order_raw == 4,
        });
    }

    let mut saw_m_end = false;
    for &l in &lines[4 + na + nb..] {
        if l.starts_with("M  CHG") {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() >= 3 {
                let cnt: usize = t[2].parse().map_err(|_| "bad M  CHG count")?;
                for p in 0..cnt {
                    let ia = t
                        .get(3 + 2 * p)
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|&idx| (1..=na).contains(&idx))
                        .ok_or("bad M  CHG atom index")?;
                    let iv = t
                        .get(4 + 2 * p)
                        .and_then(|s| s.parse::<i32>().ok())
                        .ok_or("bad M  CHG value")?;
                    sdf_atoms[ia - 1].charge = iv;
                }
            }
        } else if l.trim_end() == "M  END" {
            saw_m_end = true;
            break;
        }
    }
    if !saw_m_end {
        return Err("SDF molecule lacks M  END".to_string());
    }

    if has_arom_bond4 {
        kekulize_bond_type_4(&sdf_atoms, &mut sdf_bonds);
    }

    build_prepared_ligand(name, &sdf_atoms, &sdf_bonds, gnina_v133)
}

/// Minimal MDL V3000 connection-table reader (atoms, bonds, `CHG=`), lines after the counts line.
/// Coordinates are parsed as `f64` with no fixed-column rounding.
fn parse_v3000_ctab(lines: &[&str]) -> Result<(Vec<SdfAtom>, Vec<SdfBond>), String> {
    // Join continuation lines ("-" at the end) and strip the "M  V30 " prefix.
    let mut records: Vec<String> = Vec::new();
    let mut carry = String::new();
    let mut saw_end = false;
    for &l in lines {
        if l.trim_end() == "M  END" { saw_end = true; break; }
        let Some(body) = l.strip_prefix("M  V30 ") else { continue; };
        let body = body.trim_end();
        if let Some(head) = body.strip_suffix('-') {
            carry.push_str(head);
            continue;
        }
        carry.push_str(body);
        records.push(std::mem::take(&mut carry));
    }
    if !saw_end { return Err("V3000 molecule lacks M  END".to_string()); }
    let mut atoms: Vec<SdfAtom> = Vec::new();
    let mut bonds: Vec<SdfBond> = Vec::new();
    let mut counts: Option<(usize, usize)> = None;
    let mut block = "";
    for rec in &records {
        let t: Vec<&str> = rec.split_whitespace().collect();
        match t.as_slice() {
            ["BEGIN", "CTAB"] | ["END", "CTAB"] => {}
            ["BEGIN", "ATOM"] => block = "atom",
            ["BEGIN", "BOND"] => block = "bond",
            ["END", "ATOM"] | ["END", "BOND"] => block = "",
            ["BEGIN", other] => return Err(format!("unsupported V3000 block {other}")),
            ["COUNTS", na, nb, ..] => {
                counts = Some((
                    na.parse().map_err(|_| "bad V3000 atom count")?,
                    nb.parse().map_err(|_| "bad V3000 bond count")?,
                ));
            }
            [index, kind, x, y, zc, _aamap, props @ ..] if block == "atom" => {
                let k = atoms.len() + 1;
                if index.parse::<usize>().ok() != Some(k) {
                    return Err(format!("V3000 atom index {index} out of order (expected {k})"));
                }
                let sym = kind.trim_matches('"');
                let z = symbol_to_z(sym)
                    .ok_or_else(|| format!("unsupported ligand element symbol {sym:?} on atom {k}"))?;
                let mut xyz = [0.0f64; 3];
                for (slot, text) in xyz.iter_mut().zip([x, y, zc]) {
                    *slot = text.parse::<f64>().map_err(|_| format!("bad coordinate on V3000 atom {k}"))?;
                    if !slot.is_finite() { return Err(format!("non-finite coordinate on SDF atom {k}")); }
                }
                let mut charge = 0;
                for prop in props {
                    if let Some(v) = prop.strip_prefix("CHG=") {
                        charge = v.parse::<i32>().map_err(|_| format!("bad CHG on V3000 atom {k}"))?;
                    }
                }
                atoms.push(SdfAtom { z, xyz, charge });
            }
            [index, kind, a, b, ..] if block == "bond" => {
                let k = bonds.len() + 1;
                if index.parse::<usize>().ok() != Some(k) {
                    return Err(format!("V3000 bond index {index} out of order (expected {k})"));
                }
                let (a, b): (usize, usize) = (
                    a.parse().map_err(|_| format!("bad bond atom 1 on bond {k}"))?,
                    b.parse().map_err(|_| format!("bad bond atom 2 on bond {k}"))?,
                );
                let order_raw: u8 = kind.parse().map_err(|_| format!("bad bond order on bond {k}"))?;
                if a == 0 || b == 0 || a > atoms.len() || b > atoms.len() || a == b {
                    return Err(format!("SDF bond {k} atom index out of range"));
                }
                if !(1..=4).contains(&order_raw) {
                    return Err(format!("unsupported SDF bond type {order_raw} on bond {k}"));
                }
                bonds.push(SdfBond {
                    a: a - 1, b: b - 1,
                    order: if order_raw == 4 { 1 } else { order_raw },
                    is_aromatic: order_raw == 4,
                });
            }
            _ => {}
        }
    }
    let (na, nb) = counts.ok_or("V3000 molecule lacks a COUNTS line")?;
    if atoms.is_empty() { return Err("ligand SDF has 0 atoms".to_string()); }
    if atoms.len() != na || bonds.len() != nb {
        return Err(format!("V3000 counts {na}/{nb} do not match {} atoms and {} bonds", atoms.len(), bonds.len()));
    }
    Ok((atoms, bonds))
}

/// Simple backtracking Kekulé assignment on `order == 4` bonds so aromatic SDFs get valid `1`/`2` bond orders.
fn kekulize_bond_type_4(atoms: &[SdfAtom], bonds: &mut [SdfBond]) {
    let arom_indices: Vec<usize> = bonds
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.is_aromatic.then_some(i))
        .collect();
    if arom_indices.is_empty() {
        return;
    }
    let n = atoms.len();
    let mut non_arom_bo = vec![0u8; n];
    let mut deg = vec![0u8; n];
    for b in bonds.iter() {
        deg[b.a] += 1;
        deg[b.b] += 1;
        if !b.is_aromatic {
            non_arom_bo[b.a] += b.order;
            non_arom_bo[b.b] += b.order;
        }
    }
    // Atoms that can take a Kekulé double bond (`+2` instead of `+1` across incident aromatic bonds):
    let can_double: Vec<bool> = (0..n)
        .map(|i| match atoms[i].z {
            6 => non_arom_bo[i] <= 1 && deg[i] <= 3 && atoms[i].charge == 0,
            7 => {
                (deg[i] == 2 && non_arom_bo[i] == 0 && atoms[i].charge == 0)
                    || (deg[i] == 3 && non_arom_bo[i] <= 1 && atoms[i].charge > 0)
            }
            _ => false,
        })
        .collect();

    let mut matched = vec![false; n];
    let mut assign_double = vec![false; arom_indices.len()];

    fn dfs(
        pos: usize,
        arom_indices: &[usize],
        bonds: &[SdfBond],
        can_double: &[bool],
        matched: &mut [bool],
        best: &mut (usize, Vec<bool>),
        cur_doubles: usize,
        cur: &mut Vec<bool>,
    ) {
        if pos == arom_indices.len() {
            if cur_doubles > best.0 {
                best.0 = cur_doubles;
                best.1 = cur.clone();
            }
            return;
        }
        // Upper bound pruning
        if cur_doubles + (arom_indices.len() - pos) <= best.0 {
            return;
        }
        let b = bonds[arom_indices[pos]];
        if can_double[b.a] && can_double[b.b] && !matched[b.a] && !matched[b.b] {
            matched[b.a] = true;
            matched[b.b] = true;
            cur[pos] = true;
            dfs(
                pos + 1,
                arom_indices,
                bonds,
                can_double,
                matched,
                best,
                cur_doubles + 1,
                cur,
            );
            cur[pos] = false;
            matched[b.a] = false;
            matched[b.b] = false;
        }
        dfs(
            pos + 1,
            arom_indices,
            bonds,
            can_double,
            matched,
            best,
            cur_doubles,
            cur,
        );
    }

    let mut best = (0usize, assign_double.clone());
    if arom_indices.len() <= 40 {
        dfs(
            0,
            &arom_indices,
            bonds,
            &can_double,
            &mut matched,
            &mut best,
            0,
            &mut assign_double,
        );
    }
    for (k, &b_idx) in arom_indices.iter().enumerate() {
        bonds[b_idx].order = if best.1[k] { 2 } else { 1 };
    }
}

fn build_prepared_ligand(
    name: String,
    sdf_atoms: &[SdfAtom],
    sdf_bonds: &[SdfBond],
    gnina_v133: bool,
) -> Result<PreparedLigand, String> {
    let n_sdf = sdf_atoms.len();
    let mut sdf_adj: Vec<Vec<(usize, u8, bool)>> = vec![Vec::new(); n_sdf];
    for b in sdf_bonds {
        sdf_adj[b.a].push((b.b, b.order, b.is_aromatic));
        sdf_adj[b.b].push((b.a, b.order, b.is_aromatic));
    }

    // Map SDF atoms -> heavy atoms (`0..n_heavy`).
    let mut sdf_to_heavy: Vec<Option<usize>> = vec![None; n_sdf];
    let mut heavy_sdf_indices: Vec<usize> = Vec::new();
    for (i, a) in sdf_atoms.iter().enumerate() {
        if a.z != 1 {
            sdf_to_heavy[i] = Some(heavy_sdf_indices.len());
            heavy_sdf_indices.push(i);
        }
    }
    let n_heavy = heavy_sdf_indices.len();
    if n_heavy == 0 {
        return Err("ligand contains no heavy atoms".to_string());
    }

    // Heavy-atom bond graph
    let mut heavy_bonds: Vec<(usize, usize, u8, bool)> = Vec::new();
    let mut heavy_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_heavy]; // (nbr_heavy, bond_idx)
    for b in sdf_bonds {
        if let (Some(hu), Some(hv)) = (sdf_to_heavy[b.a], sdf_to_heavy[b.b]) {
            let b_idx = heavy_bonds.len();
            heavy_bonds.push((hu, hv, b.order, b.is_aromatic));
            heavy_adj[hu].push((hv, b_idx));
            heavy_adj[hv].push((hu, b_idx));
        }
    }

    // Ring perception on heavy-atom graph: edge `b_idx` is in a ring iff `hu` can still reach `hv` when `b_idx` is skipped.
    let mut bond_in_ring = vec![false; heavy_bonds.len()];
    let mut atom_in_ring = vec![false; n_heavy];
    {
        let mut q = VecDeque::new();
        let mut seen = vec![false; n_heavy];
        for (b_idx, &(hu, hv, _, _)) in heavy_bonds.iter().enumerate() {
            seen.fill(false);
            q.clear();
            seen[hu] = true;
            q.push_back(hu);
            let mut reachable = false;
            while let Some(cur) = q.pop_front() {
                if cur == hv {
                    reachable = true;
                    break;
                }
                for &(nxt, e_idx) in &heavy_adj[cur] {
                    if e_idx == b_idx || seen[nxt] {
                        continue;
                    }
                    seen[nxt] = true;
                    q.push_back(nxt);
                }
            }
            if reachable {
                bond_in_ring[b_idx] = true;
                atom_in_ring[hu] = true;
                atom_in_ring[hv] = true;
            }
        }
    }

    // Detect aromatic rings (either explicit bond order 4 or planar conjugated 5/6-membered Kekulé rings).
    let atom_is_aromatic = detect_ligand_aromatic_atoms(
        &heavy_sdf_indices,
        sdf_atoms,
        &heavy_bonds,
        &heavy_adj,
        &bond_in_ring,
    );

    // Perceive implicit hydrogens & XS types for every heavy atom (`0..n_heavy`).
    let mut implicit_h_counts = vec![0usize; n_heavy];
    let mut explicit_h_counts = vec![0usize; n_heavy];
    for (hi, &si) in heavy_sdf_indices.iter().enumerate() {
        let a = &sdf_atoms[si];
        let mut bo_sum: i32 = 0;
        let mut exp_h = 0usize;
        for &(nbr_sdf, ord, _) in &sdf_adj[si] {
            bo_sum += ord as i32;
            if sdf_atoms[nbr_sdf].z == 1 {
                exp_h += 1;
            }
        }
        explicit_h_counts[hi] = exp_h;
        let target_val: i32 = match (a.z, a.charge) {
            (6, 0) => 4,
            (6, 1 | -1) => 3,
            (7, c) if c > 0 => 3 + c,
            (7, 0) => {
                if bo_sum > 3 {
                    5
                } else {
                    3
                }
            }
            (7, c) => (3 + c).max(0),
            (8, c) if c < 0 => (2 + c).max(0),
            (8, c) if c > 0 => 2 + c,
            (8, _) => 2,
            (16, c) if c < 0 => (2 + c).max(0),
            (16, _) => {
                if bo_sum <= 2 {
                    2
                } else if bo_sum <= 4 {
                    4
                } else {
                    6
                }
            }
            (15, _) => {
                if bo_sum <= 3 {
                    3
                } else {
                    5
                }
            }
            _ => bo_sum,
        };
        implicit_h_counts[hi] = (target_val - bo_sum).max(0) as usize;
    }

    // Also include smina geometric heavy-heavy heteroatom contacts (`d < 1.1 * (r_i + r_j)`) matching `kite3_sdf_typing`.
    let mut bonded_het = vec![false; n_heavy];
    for (hi, &si) in heavy_sdf_indices.iter().enumerate() {
        for &(hj, _) in &heavy_adj[hi] {
            if is_ad_heteroatom_z(sdf_atoms[heavy_sdf_indices[hj]].z) {
                bonded_het[hi] = true;
            }
        }
        for (hj, &sj) in heavy_sdf_indices.iter().enumerate() {
            if hj == hi {
                continue;
            }
            let lim = 1.1 * (covalent_radius_z(sdf_atoms[si].z) + covalent_radius_z(sdf_atoms[sj].z));
            if dist_sq3(sdf_atoms[si].xyz, sdf_atoms[sj].xyz) < lim * lim
                && is_ad_heteroatom_z(sdf_atoms[sj].z)
            {
                bonded_het[hi] = true;
            }
        }
    }

    // Helper: is heavy carbon `hc` doubly bonded to O, S, or N (carbonyl / thiocarbonyl / imine / guanidinium)?
    let carbon_has_cx_double = |hc: usize| -> bool {
        if sdf_atoms[heavy_sdf_indices[hc]].z != 6 {
            return false;
        }
        heavy_adj[hc].iter().any(|&(nbr, b_idx)| {
            let z_n = sdf_atoms[heavy_sdf_indices[nbr]].z;
            let (_, _, ord, is_ar) = heavy_bonds[b_idx];
            !is_ar && ord == 2 && matches!(z_n, 7 | 8 | 16)
        })
    };
    let atom_has_xo_double = |ha: usize| -> bool {
        let z_a = sdf_atoms[heavy_sdf_indices[ha]].z;
        if !matches!(z_a, 6 | 15 | 16) {
            return false;
        }
        heavy_adj[ha].iter().any(|&(nbr, b_idx)| {
            let z_n = sdf_atoms[heavy_sdf_indices[nbr]].z;
            let (_, _, ord, _) = heavy_bonds[b_idx];
            ord == 2 && matches!(z_n, 8 | 16)
        })
    };

    let mut heavy_xs = Vec::with_capacity(n_heavy);
    let mut perceived_polar_h = 0usize;
    for (hi, &si) in heavy_sdf_indices.iter().enumerate() {
        let a = &sdf_atoms[si];
        let tot_h = explicit_h_counts[hi] + implicit_h_counts[hi];
        if a.z != 6 {
            perceived_polar_h += tot_h;
        }
        let bonded_hd = a.z != 6 && tot_h > 0;
        let xs = match a.z {
            6 => {
                if bonded_het[hi] {
                    AtomXs::CP
                } else {
                    AtomXs::CH
                }
            }
            7 => {
                let heavy_deg = heavy_adj[hi].len();
                let tot_deg = heavy_deg + tot_h;
                let mut bo_sum = tot_h as usize;
                for &(_, b_idx) in &heavy_adj[hi] {
                    bo_sum += heavy_bonds[b_idx].2 as usize;
                }
                let conj_carbonyl = heavy_adj[hi].iter().any(|&(nbr, _)| atom_has_xo_double(nbr));
                let is_acceptor = if gnina_v133 {
                    let sp2 = atom_is_aromatic[hi] || heavy_adj[hi].iter().any(|&(nbr, bond)| {
                        let adjacent_z = sdf_atoms[heavy_sdf_indices[nbr]].z;
                        let amidine = adjacent_z == 6 && heavy_adj[nbr].iter().any(|&(other, k)| {
                            heavy_bonds[k].2 == 2 && sdf_atoms[heavy_sdf_indices[other]].z == 7
                        });
                        heavy_bonds[bond].2 == 2 || atom_is_aromatic[nbr] ||
                            amidine || (matches!(adjacent_z, 6 | 7) && atom_has_xo_double(nbr))
                    });
                    !(tot_deg == 4 || (tot_deg == 3 && sp2))
                } else if a.charge > 0 || tot_deg >= 4 || bo_sum >= 4 {
                    false
                } else if tot_deg <= 2 {
                    true
                } else {
                    // tot_deg == 3, charge <= 0, bo_sum == 3:
                    !atom_is_aromatic[hi] && !conj_carbonyl
                };
                match (bonded_hd, is_acceptor) {
                    (false, false) => AtomXs::NP,
                    (true, false) => AtomXs::ND,
                    (false, true) => AtomXs::NA,
                    (true, true) => AtomXs::NDA,
                }
            }
            8 => {
                if bonded_hd {
                    AtomXs::ODA
                } else {
                    AtomXs::OA
                }
            }
            9 => AtomXs::FH,
            15 => AtomXs::P,
            16 => AtomXs::SP,
            17 => AtomXs::ClH,
            35 => AtomXs::BrH,
            53 => AtomXs::IH,
            5 => AtomXs::BH,
            _ => AtomXs::MetD,
        };
        heavy_xs.push(xs);
    }

    // Linear `sp` check (`#` triple bond or cumulated `=X=`):
    let is_linear_sp: Vec<bool> = (0..n_heavy)
        .map(|hi| {
            let has_triple = heavy_adj[hi]
                .iter()
                .any(|&(_, b_idx)| heavy_bonds[b_idx].2 == 3);
            let double_cnt = heavy_adj[hi]
                .iter()
                .filter(|&&(_, b_idx)| heavy_bonds[b_idx].2 == 2 && !heavy_bonds[b_idx].3)
                .count();
            has_triple || (double_cnt >= 2 && heavy_adj[hi].len() == 2)
        })
        .collect();

    // Rotatable bond selection (Vina / smina / PDBQT default: heavy rotors, amides/guanidiniums/rings/sp locked)
    let mut bond_is_rotatable = vec![false; heavy_bonds.len()];
    for (b_idx, &(hu, hv, ord, is_ar)) in heavy_bonds.iter().enumerate() {
        if ord != 1 || is_ar || bond_in_ring[b_idx] {
            continue;
        }
        if heavy_adj[hu].len() < 2 || heavy_adj[hv].len() < 2 {
            continue;
        }
        if is_linear_sp[hu] || is_linear_sp[hv] {
            continue;
        }
        // Planar C-N amide / thioamide / amidine / guanidinium lock
        let zu = sdf_atoms[heavy_sdf_indices[hu]].z;
        let zv = sdf_atoms[heavy_sdf_indices[hv]].z;
        if (zu == 6 && zv == 7 && carbon_has_cx_double(hu))
            || (zv == 6 && zu == 7 && carbon_has_cx_double(hv))
        {
            let hn = if zu == 7 { hu } else { hv };
            let tot_deg_n = heavy_adj[hn].len() + explicit_h_counts[hn] + implicit_h_counts[hn];
            if tot_deg_n <= 3 {
                continue;
            }
        }
        bond_is_rotatable[b_idx] = true;
    }

    // Partition heavy atoms into rigid clusters by cutting rotatable bonds.
    let mut comp_of = vec![usize::MAX; n_heavy];
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for start in 0..n_heavy {
        if comp_of[start] != usize::MAX {
            continue;
        }
        let cid = clusters.len();
        let mut members = Vec::new();
        let mut q = VecDeque::new();
        comp_of[start] = cid;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            members.push(u);
            for &(v, b_idx) in &heavy_adj[u] {
                if bond_is_rotatable[b_idx] || comp_of[v] != usize::MAX {
                    continue;
                }
                comp_of[v] = cid;
                q.push_back(v);
            }
        }
        clusters.push(members);
    }

    // Build cluster-tree adjacency across rotatable bonds; if ligand has multiple disconnected components,
    // pick the largest heavy-atom component as the primary tree and attach any tiny counterion rigidly to Segment 0.
    let n_cl = clusters.len();
    let mut cl_adj: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n_cl]; // (nbr_cl, atom_in_this, atom_in_nbr)
    for (b_idx, &(hu, hv, _, _)) in heavy_bonds.iter().enumerate() {
        if bond_is_rotatable[b_idx] {
            let cu = comp_of[hu];
            let cv = comp_of[hv];
            if cu != cv {
                cl_adj[cu].push((cv, hu, hv));
                cl_adj[cv].push((cu, hv, hu));
            }
        }
    }

    // Choose root cluster minimizing maximum graph eccentricity (weighted by cluster size, matching PDBQT root choice).
    let polar_counts: Vec<usize> = heavy_sdf_indices.iter().enumerate().map(|(hi, &si)| {
        if matches!(sdf_atoms[si].z, 7 | 8 | 16) {
            explicit_h_counts[hi] + implicit_h_counts[hi]
        } else { 0 }
    }).collect();
    let root_cl = if gnina_v133 {
        comp_of[minimax_root_atom(&heavy_adj, &polar_counts)]
    } else {
        choose_central_root_cluster(&clusters, &cl_adj)
    };

    // BFS from `root_cl` to order segments `0..S` topologically (`parent < child`).
    let mut cl_to_seg = vec![usize::MAX; n_cl];
    let mut segments: Vec<RigidSegment> = Vec::with_capacity(n_cl);
    cl_to_seg[root_cl] = 0;

    let mut root_atoms = clusters[root_cl].clone();
    // Attach any disconnected fragments (not reachable from `root_cl`) rigidly to Segment 0 so every SDF atom is accounted for.
    let mut reachable_cl = vec![false; n_cl];
    let mut bfs = VecDeque::new();
    reachable_cl[root_cl] = true;
    bfs.push_back(root_cl);

    let mut tree_edges: Vec<(usize, usize, usize, usize)> = Vec::new(); // (parent_cl, child_cl, axis_from_heavy, pivot_heavy)
    while let Some(c) = bfs.pop_front() {
        for &(nc, atom_c, atom_nc) in &cl_adj[c] {
            if !reachable_cl[nc] {
                reachable_cl[nc] = true;
                tree_edges.push((c, nc, atom_c, atom_nc));
                bfs.push_back(nc);
            }
        }
    }
    if gnina_v133 {
        let sizes: Vec<usize> = clusters.iter()
            .map(|members| members.iter().map(|&i| 1 + polar_counts[i]).sum()).collect();
        let mut children = vec![Vec::new(); n_cl];
        for edge in &tree_edges { children[edge.0].push(*edge); }
        for branch in &mut children {
            branch.sort_by_key(|&(_, child, atom, _)| (atom, std::cmp::Reverse(sizes[child]), child));
        }
        tree_edges.clear();
        let mut stack: Vec<_> = children[root_cl].iter().rev().copied().collect();
        while let Some(edge) = stack.pop() {
            tree_edges.push(edge);
            stack.extend(children[edge.1].iter().rev().copied());
        }
    }
    for (cid, members) in clusters.iter().enumerate() {
        if !reachable_cl[cid] {
            cl_to_seg[cid] = 0;
            root_atoms.extend_from_slice(members);
        }
    }
    root_atoms.sort_unstable();

    let mut root_sum = [0.0; 3];
    for &hi in &root_atoms {
        root_sum = add3(root_sum, sdf_atoms[heavy_sdf_indices[hi]].xyz);
    }
    let root_origin_ref = if gnina_v133 {
        sdf_atoms[heavy_sdf_indices[root_atoms[0]]].xyz.map(|v| v as f32 as f64)
    } else {
        scale3(root_sum, 1.0 / (root_atoms.len() as f64))
    };

    segments.push(RigidSegment {
        parent: None,
        axis_from_heavy: 0,
        pivot_heavy: 0,
        ref_origin: root_origin_ref,
        heavy_atoms: root_atoms,
    });

    for (p_cl, c_cl, from_h, pivot_h) in tree_edges {
        let seg_idx = segments.len();
        cl_to_seg[c_cl] = seg_idx;
        let mut c_atoms = clusters[c_cl].clone();
        c_atoms.sort_unstable();
        let ref_origin = sdf_atoms[heavy_sdf_indices[pivot_h]].xyz;
        segments.push(RigidSegment {
            parent: Some(cl_to_seg[p_cl]),
            axis_from_heavy: from_h,
            pivot_heavy: pivot_h,
            ref_origin,
            heavy_atoms: c_atoms,
        });
    }
    if gnina_v133 {
        for seg in &mut segments {
            seg.ref_origin = seg.ref_origin.map(|v| v as f32 as f64);
        }
    }

    // The immobile axis endpoint is stored in the parent's coordinate frame.
    if gnina_v133 {
        let mut native_children = vec![Vec::new(); segments.len()];
        for (i, seg) in segments.iter().enumerate().skip(1) {
            native_children[seg.parent.unwrap()].push(i);
        }
        for parent in 0..segments.len() {
            let mut members = std::mem::take(&mut segments[parent].heavy_atoms);
            let own_pivot = segments[parent].pivot_heavy;
            let mut ordered = Vec::with_capacity(members.len() + native_children[parent].len());
            for atom in members.drain(..) {
                if parent == 0 || atom != own_pivot { ordered.push(atom); }
                for &child in &native_children[parent] {
                    if segments[child].axis_from_heavy == atom { ordered.push(segments[child].pivot_heavy); }
                }
            }
            segments[parent].heavy_atoms = ordered;
        }
    }

    let mut heavy_seg = vec![0usize; n_heavy];
    for (s_idx, seg) in segments.iter().enumerate() {
        for &hi in &seg.heavy_atoms {
            heavy_seg[hi] = s_idx;
        }
    }

    let mut heavy_atoms = Vec::with_capacity(n_heavy);
    let mut rg_sum_sq = 0.0;
    for (hi, &si) in heavy_sdf_indices.iter().enumerate() {
        let s = heavy_seg[hi];
        let xyz = sdf_atoms[si].xyz;
        let rel_xyz = ligand_local(xyz, segments[s].ref_origin, gnina_v133);
        rg_sum_sq += dist_sq3(xyz, root_origin_ref);
        heavy_atoms.push(LigandHeavyAtom {
            sdf_index: si,
            element: sdf_atoms[si].z,
            ref_xyz: xyz,
            xs: heavy_xs[hi],
            segment: s,
            rel_xyz,
        });
    }
    let gyration_radius = if gnina_v133 {
        let mut sum = 0.0f32;
        for atom in segments.iter().flat_map(|seg| &seg.heavy_atoms) {
            let r = ligand_local(heavy_atoms[*atom].ref_xyz, root_origin_ref, true).map(|v| v as f32);
            sum += r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        }
        (sum / n_heavy as f32).sqrt() as f64
    } else {
        (rg_sum_sq / n_heavy as f64).sqrt().max(1.0)
    };

    // Map every original SDF atom (`0..n_sdf`, including any explicit H!) to its rigid segment + local offset.
    let mut sdf_output_atoms = Vec::with_capacity(n_sdf);
    for (si, a) in sdf_atoms.iter().enumerate() {
        let seg_idx = if let Some(hi) = sdf_to_heavy[si] {
            heavy_seg[hi]
        } else {
            // Explicit hydrogen: attach to the rigid fragment of its bonded heavy atom, or segment 0 if isolated.
            // GNINA writes the hydrogen into the branch of its heavy atom. A branch's first atom (the axis end)
            // is kept in the parent frame for its own coordinates, but its hydrogens still turn with the
            // child fragment, so the fragment (not `heavy_seg`) decides the segment.
            sdf_adj[si]
                .iter()
                .find_map(|&(nbr, _, _)| sdf_to_heavy[nbr].map(|hi| cl_to_seg[comp_of[hi]]))
                .unwrap_or(0)
        };
        sdf_output_atoms.push(SdfOutputAtom {
            segment: seg_idx,
            rel_xyz: ligand_local(a.xyz, segments[seg_idx].ref_origin, gnina_v133),
        });
    }

    // All-pairs topological bond distances on heavy-atom graph (`>= 4` bonds & different segments -> `intra_pairs`).
    let mut intra_pairs = Vec::new();
    let mut dist = vec![u32::MAX; n_heavy];
    let mut q = VecDeque::new();
    for i in 0..n_heavy {
        dist.fill(u32::MAX);
        q.clear();
        dist[i] = 0;
        q.push_back(i);
        while let Some(u) = q.pop_front() {
            let du = dist[u];
            if du >= 4 {
                continue;
            }
            for &(v, _) in &heavy_adj[u] {
                if dist[v] == u32::MAX {
                    dist[v] = du + 1;
                    q.push_back(v);
                }
            }
        }
        for j in (i + 1)..n_heavy {
            let on_axis = gnina_v133 && [
                (i, heavy_seg[j]), (j, heavy_seg[i]),
            ].iter().any(|&(atom, segment)| segment != 0 &&
                (segments[segment].axis_from_heavy == atom || segments[segment].pivot_heavy == atom));
            if !on_axis && heavy_seg[i] != heavy_seg[j] && dist[j] >= 4 {
                intra_pairs.push((i, j));
            }
        }
    }
    if gnina_v133 {
        let order: Vec<_> = segments.iter().flat_map(|seg| seg.heavy_atoms.iter().copied()).collect();
        if order.len() != n_heavy {
            return Err("GNINA motion order did not cover the heavy-atom graph".into());
        }
        let mut rank = vec![usize::MAX; n_heavy];
        for (new, &old) in order.iter().enumerate() {
            if rank[old] != usize::MAX { return Err("GNINA motion order repeated an atom".into()); }
            rank[old] = new;
        }
        heavy_atoms = order.iter().map(|&i| heavy_atoms[i]).collect();
        for seg in &mut segments {
            seg.axis_from_heavy = rank[seg.axis_from_heavy];
            seg.pivot_heavy = rank[seg.pivot_heavy];
            for atom in &mut seg.heavy_atoms { *atom = rank[*atom]; }
        }
        for (a, b) in &mut intra_pairs {
            (*a, *b) = (rank[*a].min(rank[*b]), rank[*a].max(rank[*b]));
        }
        intra_pairs.sort_unstable();
    }

    // Resolve each table index in the final motion order. Keep the pair sequence
    // intact, since the energy and forces are accumulated in that order.
    let intra_pairs = intra_pairs.into_iter().map(|(a, b)| IntraPair {
        a,
        b,
        native_table_index: heavy_atoms[a].xs.index() * NUM_XS_ALL + heavy_atoms[b].xs.index(),
    }).collect();
    let num_active_torsions = segments.len().saturating_sub(1);
    Ok(PreparedLigand {
        name,
        num_sdf_atoms: n_sdf,
        perceived_polar_h,
        heavy_atoms,
        sdf_output_atoms,
        segments,
        intra_pairs,
        num_active_torsions,
        root_origin_ref,
        gyration_radius,
        gnina_v133,
    })
}

/// Coordinate order and frame origins for a pose read through GNINA's ligand front end.
pub struct ScoringFrame {
    pub heavy_atoms: Vec<(usize, [f32; 3])>,
    pub pivot: Option<usize>,
    pub source_origin: [f32; 3],
    pub world_origin: [f32; 3],
}

pub fn scoring_frames(
    atoms: &[(u8, [f64; 3], i32)],
    bonds: &[(usize, usize, u8)],
) -> Result<Vec<ScoringFrame>, String> {
    if bonds.iter().any(|&(a, b, _)| a >= atoms.len() || b >= atoms.len()) {
        return Err("ligand bond index is outside the atom block".into());
    }
    let atoms: Vec<_> = atoms.iter().map(|&(z, xyz, charge)| SdfAtom {z, xyz, charge}).collect();
    let mut bonds: Vec<_> = bonds.iter().map(|&(a, b, order)| SdfBond {
        a, b, order, is_aromatic: order == 4,
    }).collect();
    if bonds.iter().any(|bond| bond.is_aromatic) {
        kekulize_bond_type_4(&atoms, &mut bonds);
    }
    let ligand = build_prepared_ligand(String::new(), &atoms, &bonds, true)?;
    let mut scratch = TreeScratch::new(&ligand);
    ligand.forward_kinematics(&Conf::reference(&ligand), &mut scratch);
    Ok(ligand.segments.iter().enumerate().map(|(index, segment)| ScoringFrame {
        heavy_atoms: segment.heavy_atoms.iter().map(|&h| (
            ligand.heavy_atoms[h].sdf_index,
            scratch.heavy_xyz[h].map(|x| x as f32),
        )).collect(),
        pivot: segment.parent.map(|_| ligand.heavy_atoms[segment.pivot_heavy].sdf_index),
        source_origin: segment.ref_origin.map(|x| x as f32),
        world_origin: scratch.seg_origins[index].map(|x| x as f32),
    }).collect())
}

fn ligand_local(xyz: [f64; 3], origin: [f64; 3], native: bool) -> [f64; 3] {
    if native {
        std::array::from_fn(|i| (xyz[i] as f32 - origin[i] as f32) as f64)
    } else {
        sub3(xyz, origin)
    }
}

fn minimax_root_atom(graph: &[Vec<(usize, usize)>], hydrogens: &[usize]) -> usize {
    (0..graph.len()).min_by_key(|&excluded| {
        let mut visited = vec![false; graph.len()];
        visited[excluded] = true;
        let mut largest = usize::from(hydrogens[excluded] > 0);
        for start in 0..graph.len() {
            if visited[start] { continue; }
            visited[start] = true;
            let mut frontier = vec![start];
            let mut size = 0;
            while let Some(atom) = frontier.pop() {
                size += 1 + hydrogens[atom];
                for &(neighbor, _) in &graph[atom] {
                    if !visited[neighbor] {
                        visited[neighbor] = true;
                        frontier.push(neighbor);
                    }
                }
            }
            largest = largest.max(size);
        }
        largest
    }).expect("nonempty heavy-atom graph")
}

fn choose_central_root_cluster(
    clusters: &[Vec<usize>],
    cl_adj: &[Vec<(usize, usize, usize)>],
) -> usize {
    let n = clusters.len();
    // Pick largest connected component of clusters first.
    let mut comp_id = vec![usize::MAX; n];
    let mut best_comp = 0usize;
    let mut best_comp_atoms = 0usize;
    let mut cur_comp = 0usize;
    let mut q = VecDeque::new();
    for start in 0..n {
        if comp_id[start] != usize::MAX {
            continue;
        }
        let mut atoms_cnt = 0usize;
        comp_id[start] = cur_comp;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            atoms_cnt += clusters[u].len();
            for &(v, _, _) in &cl_adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cur_comp;
                    q.push_back(v);
                }
            }
        }
        if atoms_cnt > best_comp_atoms {
            best_comp_atoms = atoms_cnt;
            best_comp = cur_comp;
        }
        cur_comp += 1;
    }

    let mut best_root = 0usize;
    let mut best_key = (usize::MAX, 0usize); // minimize max_depth, tie-break by larger cluster size
    let mut dist = vec![usize::MAX; n];
    for cand in 0..n {
        if comp_id[cand] != best_comp {
            continue;
        }
        dist.fill(usize::MAX);
        q.clear();
        dist[cand] = 0;
        q.push_back(cand);
        let mut max_d = 0usize;
        while let Some(u) = q.pop_front() {
            max_d = max_d.max(dist[u]);
            for &(v, _, _) in &cl_adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = dist[u] + 1;
                    q.push_back(v);
                }
            }
        }
        let cand_size = clusters[cand].len();
        if max_d < best_key.0 || (max_d == best_key.0 && cand_size > best_key.1) {
            best_key = (max_d, cand_size);
            best_root = cand;
        }
    }
    best_root
}

fn detect_ligand_aromatic_atoms(
    heavy_sdf_indices: &[usize],
    sdf_atoms: &[SdfAtom],
    heavy_bonds: &[(usize, usize, u8, bool)],
    heavy_adj: &[Vec<(usize, usize)>],
    bond_in_ring: &[bool],
) -> Vec<bool> {
    let n = heavy_sdf_indices.len();
    let mut is_arom = vec![false; n];
    for &(hu, hv, _, is_ar) in heavy_bonds {
        if is_ar {
            is_arom[hu] = true;
            is_arom[hv] = true;
        }
    }

    // Planar sp2 conjugated 5- and 6-membered rings for Kekulé SDF inputs:
    let mut ring_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b_idx, &(hu, hv, _, _)) in heavy_bonds.iter().enumerate() {
        if bond_in_ring[b_idx] {
            ring_adj[hu].push(hv);
            ring_adj[hv].push(hu);
        }
    }

    for start in 0..n {
        if ring_adj[start].len() < 2 {
            continue;
        }
        let mut stack: Vec<(usize, [usize; 6], usize)> = Vec::new();
        for &n1 in &ring_adj[start] {
            if n1 > start {
                stack.push((n1, [start, n1, 0, 0, 0, 0], 2));
            }
        }
        while let Some((curr, path, len)) = stack.pop() {
            for &nxt in &ring_adj[curr] {
                if nxt == start && (len == 5 || len == 6) {
                    if path[1] < path[len - 1]
                        && is_kekule_aromatic_ring(&path[..len], heavy_sdf_indices, sdf_atoms, heavy_bonds, heavy_adj)
                    {
                        for &v in &path[..len] {
                            is_arom[v] = true;
                        }
                    }
                    continue;
                }
                if nxt <= start || len >= 6 || path[..len].contains(&nxt) {
                    continue;
                }
                let mut np = path;
                np[len] = nxt;
                stack.push((nxt, np, len + 1));
            }
        }
    }
    is_arom
}

fn is_kekule_aromatic_ring(
    ring: &[usize],
    heavy_sdf_indices: &[usize],
    sdf_atoms: &[SdfAtom],
    heavy_bonds: &[(usize, usize, u8, bool)],
    heavy_adj: &[Vec<(usize, usize)>],
) -> bool {
    let mut pi_e = 0usize;
    for &hi in ring {
        let a = &sdf_atoms[heavy_sdf_indices[hi]];
        let has_ring_double = heavy_adj[hi].iter().any(|&(nbr, b_idx)| {
            ring.contains(&nbr) && (heavy_bonds[b_idx].2 == 2 || heavy_bonds[b_idx].3)
        });
        let has_exo_double = heavy_adj[hi].iter().any(|&(nbr, b_idx)| {
            !ring.contains(&nbr) && heavy_bonds[b_idx].2 == 2
        });
        let heavy_deg = heavy_adj[hi].len();
        match a.z {
            6 => {
                if heavy_deg > 3 {
                    return false;
                }
                if has_ring_double {
                    pi_e += 1;
                } else if has_exo_double {
                    // e.g. pyridone / pyrimidinone carbonyl carbon contributes 0 pi electrons to ring
                } else {
                    return false;
                }
            }
            7 => {
                if heavy_deg > 3 {
                    return false;
                }
                if has_ring_double {
                    pi_e += 1;
                } else {
                    pi_e += 2; // pyrrole / indole / pyridone NH or tertiary ring N lone pair
                }
            }
            8 | 16 => {
                if heavy_deg > 2 || has_ring_double {
                    return false;
                }
                pi_e += 2; // furan / thiophene
            }
            _ => return false,
        }
    }
    // Hückel 4n + 2 (6 pi electrons for 5- and 6-membered rings)
    pi_e == 6
}

#[cfg(test)]
mod v3000_tests {
    use super::*;

    const V2000: &str = "ethanol
  test

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.1235    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.0000    1.2000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.9600    1.2000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
  3  4  1  0
M  END
$$$$
";
    const V3000: &str = "ethanol
  test

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 4 3 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0.12345678 0 0 0
M  V30 2 C 1.5 0 0 0
M  V30 3 O 2 1.2 0 0
M  V30 4 H 2.96 1.2 0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 2 3
M  V30 3 1 3 4
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";

    #[test]
    fn v3000_matches_v2000_and_keeps_full_precision() {
        let a = parse_single_ligand_sdf(V2000).unwrap();
        let b = parse_single_ligand_sdf(V3000).unwrap();
        assert_eq!((a.num_sdf_atoms, a.heavy_atoms.len()), (b.num_sdf_atoms, b.heavy_atoms.len()));
        assert_eq!(b.num_sdf_atoms, 4);
        assert_eq!(b.heavy_atoms[0].ref_xyz[0], 0.12345678);
        assert_eq!(a.heavy_atoms[0].ref_xyz[0], 0.1235);
        assert_eq!(a.perceived_polar_h, b.perceived_polar_h);
    }

    #[test]
    fn v3000_count_mismatch_is_rejected() {
        assert!(parse_single_ligand_sdf(&V3000.replace("COUNTS 4 3", "COUNTS 5 3")).is_err());
    }
}
