//! Rigid frames and postorder derivatives used by QVina's PDBQT tree.
use crate::qvina_sincos_dd::sin_cos_half;
use crate::prep::{add3, cross3, dot3, mat3_vec, scale3, sub3, Conf, PreparedLigand, TreeScratch};

pub struct Kinematics {
    offset: Vec<[f64; 3]>,
    axis: Vec<[f64; 3]>,
    children: Vec<Vec<usize>>,
}

pub fn quaternion_product(q: [f64; 4], p: [f64; 4]) -> [f64; 4] {
    let [a,b,c,d] = q;
    let [e,f,g,h] = p;
    [a*e-b*f-c*g-d*h, a*f+b*e+c*h-d*g,
     a*g-b*h+c*e+d*f, a*h+b*g-c*f+d*e]
}

pub fn normalized_approx(mut q: [f64; 4]) -> [f64; 4] {
    let norm = q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3];
    if (norm - 1.0).abs() >= 1e-6 {
        let inv = 1.0 / norm.sqrt();
        q.iter_mut().for_each(|value| *value *= inv);
    }
    q
}

fn matrix([a,b,c,d]: [f64; 4]) -> [[f64; 3]; 3] {
    let (aa,ab,ac,ad) = (a*a,a*b,a*c,a*d);
    let (bb,bc,bd,cc,cd,dd) = (b*b,b*c,b*d,c*c,c*d,d*d);
    [[aa+bb-cc-dd, 2.0*(-ad+bc), 2.0*(ac+bd)],
     [2.0*(ad+bc), aa-bb+cc-dd, 2.0*(-ab+cd)],
     [2.0*(-ac+bd), 2.0*(ab+cd), aa-bb-cc+dd]]
}

impl Kinematics {
    pub fn new(lig: &PreparedLigand) -> Self {
        let n = lig.segments.len();
        let mut data = Self {
            offset: vec![[0.0; 3]; n], axis: vec![[0.0; 3]; n], children: vec![Vec::new(); n],
        };
        for (i, segment) in lig.segments.iter().enumerate().skip(1) {
            let p = segment.parent.unwrap();
            let delta = sub3(segment.ref_origin, lig.heavy_atoms[segment.axis_from_heavy].ref_xyz);
            data.offset[i] = sub3(segment.ref_origin, lig.segments[p].ref_origin);
            data.axis[i] = scale3(delta, 1.0 / dot3(delta, delta).sqrt());
            data.children[p].push(i);
        }
        data
    }

    pub fn forward(&self, lig: &PreparedLigand, conf: &Conf, scratch: &mut TreeScratch) {
        scratch.seg_origins[0] = conf.position;
        self.frames(0, conf.orientation, lig, conf, scratch);
    }

    fn frames(
        &self, i: usize, orientation: [f64; 4], lig: &PreparedLigand, conf: &Conf, scratch: &mut TreeScratch,
    ) {
        let m = matrix(orientation);
        scratch.seg_rots[i] = m;
        let origin = scratch.seg_origins[i];
        for &j in &lig.segments[i].heavy_atoms {
            scratch.heavy_xyz[j] = add3(origin, mat3_vec(m, lig.heavy_atoms[j].rel_xyz));
        }
        for &child in &self.children[i] {
            let axis = mat3_vec(m, self.axis[child]);
            scratch.seg_origins[child] = add3(origin, mat3_vec(m, self.offset[child]));
            scratch.seg_axes[child] = axis;
            let (s,c) = sin_cos_half(conf.torsions[child - 1] / 2.0);
            let turn = [c, s*axis[0], s*axis[1], s*axis[2]];
            self.frames(child, normalized_approx(quaternion_product(turn, orientation)), lig, conf, scratch);
        }
    }

    pub fn backward(&self, lig: &PreparedLigand, scratch: &TreeScratch, grad: &mut [f64]) {
        let (force, torque) = self.segment_gradient(0, lig, scratch, grad);
        grad[..3].copy_from_slice(&force);
        grad[3..6].copy_from_slice(&torque);
    }

    fn segment_gradient(&self, i: usize, lig: &PreparedLigand, scratch: &TreeScratch, grad: &mut [f64]) -> ([f64; 3], [f64; 3]) {
        let origin = scratch.seg_origins[i];
        let mut force = [0.0; 3];
        let mut torque = [0.0; 3];
        for &a in &lig.segments[i].heavy_atoms {
            let f = scratch.atom_forces[a];
            force = add3(force, f);
            torque = add3(torque, cross3(sub3(scratch.heavy_xyz[a], origin), f));
        }
        for &child in &self.children[i] {
            let (f, t) = self.segment_gradient(child, lig, scratch, grad);
            force = add3(force, f);
            torque = add3(torque, add3(cross3(sub3(scratch.seg_origins[child], origin), f), t));
        }
        if i > 0 { grad[6+i-1] = dot3(torque, scratch.seg_axes[i]); }
        (force, torque)
    }
}
