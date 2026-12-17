//! Poz kurucu: `src/kitedock/fastpose.py::build_xyz` karşılığı (Rodrigues, ebeveynden çocuğa torsiyonlar, sonra kök
//! parça merkezi etrafında katı dönme ve öteleme). İşlem sırası aynıdır.

use apex_math::ReferenceMath;
#[derive(serde::Deserialize, serde::Serialize)]
pub struct PoseArrays {
    pub xyz0: Vec<[f64; 3]>,
    pub center: [f64; 3],
    pub order: Vec<usize>,
    pub bond_j: Vec<usize>,
    pub bond_k: Vec<usize>,
    pub mv_ptr: Vec<usize>,
    pub mv_idx: Vec<usize>,
}

pub fn rotmat(rv: &[f64; 3]) -> [[f64; 3]; 3] {
    let th = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
    let mut r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if th < 1e-12 {
        return r;
    }
    let (ux, uy, uz) = (rv[0] / th, rv[1] / th, rv[2] / th);
    let (s, c) = th.reference_sin_cos();
    let t = 1.0 - c;
    r[0][0] = c + ux * ux * t;
    r[0][1] = ux * uy * t - uz * s;
    r[0][2] = ux * uz * t + uy * s;
    r[1][0] = uy * ux * t + uz * s;
    r[1][1] = c + uy * uy * t;
    r[1][2] = uy * uz * t - ux * s;
    r[2][0] = uz * ux * t - uy * s;
    r[2][1] = uz * uy * t + ux * s;
    r[2][2] = c + uz * uz * t;
    r
}

/// `out`a pozu yazar (uzunluk xyz0 ile aynı).
pub fn build_xyz(p: &PoseArrays, rotvec: &[f64; 3], trans: &[f64; 3], tors: &[f64], out: &mut [[f64; 3]]) {
    let n = p.xyz0.len();
    out[..n].copy_from_slice(&p.xyz0);
    for &t in &p.order {
        let ang = tors[t];
        if ang == 0.0 {
            continue;
        }
        let (j, k) = (p.bond_j[t], p.bond_k[t]);
        let (ox, oy, oz) = (out[k][0], out[k][1], out[k][2]);
        let (ax, ay, az) = (ox - out[j][0], oy - out[j][1], oz - out[j][2]);
        let nrm = (ax * ax + ay * ay + az * az).sqrt();
        let (ux, uy, uz) = (ax / nrm, ay / nrm, az / nrm);
        let (s, c) = ang.reference_sin_cos();
        for q in p.mv_ptr[t]..p.mv_ptr[t + 1] {
            let a = p.mv_idx[q];
            let (vx, vy, vz) = (out[a][0] - ox, out[a][1] - oy, out[a][2] - oz);
            let dot = vx * ux + vy * uy + vz * uz;
            let (cx, cy, cz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
            out[a][0] = ox + vx * c + cx * s + ux * dot * (1.0 - c);
            out[a][1] = oy + vy * c + cy * s + uy * dot * (1.0 - c);
            out[a][2] = oz + vz * c + cz * s + uz * dot * (1.0 - c);
        }
    }
    let r = rotmat(rotvec);
    let ctr = p.center;
    for i in 0..n {
        let (x, y, z) = (out[i][0] - ctr[0], out[i][1] - ctr[1], out[i][2] - ctr[2]);
        for d in 0..3 {
            out[i][d] = r[d][0] * x + r[d][1] * y + r[d][2] * z + ctr[d] + trans[d];
        }
    }
}
