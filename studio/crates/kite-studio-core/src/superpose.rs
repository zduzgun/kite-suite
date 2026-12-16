//! Pure-Rust, zero-GPL rigid-body structural alignment (Horn quaternion Kabsch + BLOSUM62).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use kite_proto::{
    SuperposeMode, SuperposeRequest, SuperposeResiduePair, SuperposeResult,
};

use crate::analysis::{res3_to_code1, resolve_active_ligand};
use crate::formats::{aux_metals_to_parsed_atoms, ReceptorAuxData};
use crate::{CoreError, ParsedAtom, ParsedComplex, SecondaryStructureSpan, StudioCore};

const POCKET_RADIUS_SQ: f64 = 25.0; // 5.0 A squared
const GAP_OPEN_PENALTY: i32 = -10;
const GAP_EXTEND_PENALTY: i32 = -1;
const MIN_PRUNE_CUTOFF: f32 = 0.5;
const MAX_PRUNE_CUTOFF: f32 = 20.0;
const MAX_PRUNE_ROUNDS: usize = 10;

/// Rigid-body solution mapping mobile coordinates onto reference coordinates (`R * p + t`).
#[derive(Debug, Clone, PartialEq)]
pub struct KabschSolution {
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub rmsd: f64,
}

/// Applies rigid-body rotation `r` and translation `t` to 3D point `p`.
#[inline]
pub fn apply_rigid_transform(r: &[[f64; 3]; 3], t: &[f64; 3], p: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
    ]
}

fn validate_point_pairs(reference: &[[f64; 3]], mobile: &[[f64; 3]]) -> Result<(), CoreError> {
    if reference.len() != mobile.len() {
        return Err(CoreError::InvalidSuperpose(format!(
            "point pair lengths differ: reference={} vs mobile={}",
            reference.len(),
            mobile.len()
        )));
    }
    if reference.len() < 3 {
        return Err(CoreError::InvalidSuperpose(format!(
            "at least 3 paired points are required for Kabsch alignment, got {}",
            reference.len()
        )));
    }
    if !reference.iter().flatten().all(|v| v.is_finite())
        || !mobile.iter().flatten().all(|v| v.is_finite())
    {
        return Err(CoreError::InvalidSuperpose(
            "superpose coordinates contain non-finite values".to_string(),
        ));
    }
    Ok(())
}

fn mean_centroid(points: &[[f64; 3]]) -> [f64; 3] {
    let n = points.len() as f64;
    let mut sum = [0.0_f64; 3];
    for p in points {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

fn solve_symmetric_4x4_max_eigenvector(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        for (p, row) in a.iter().enumerate().take(3) {
            for &val in row.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }

        for p in 0..3 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r][p] = new_rp;
                        a[p][r] = new_rp;
                        a[r][q] = new_rq;
                        a[q][r] = new_rq;
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut best_col = 0;
    let mut best_val = a[0][0];
    for (col, row) in a.iter().enumerate().skip(1) {
        if row[col] > best_val {
            best_val = row[col];
            best_col = col;
        }
    }

    let mut quat = [v[0][best_col], v[1][best_col], v[2][best_col], v[3][best_col]];
    let norm = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]).sqrt();
    if norm <= 1e-15 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let sign = if quat[0] < 0.0 { -1.0 } else { 1.0 };
    for comp in &mut quat {
        *comp = (*comp / norm) * sign;
    }
    quat
}

fn quaternion_to_rotation(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    let ww = w * w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    [
        [
            ww + xx - yy - zz,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            ww - xx + yy - zz,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            ww - xx - yy + zz,
        ],
    ]
}

/// Computes optimal proper rigid transformation (`det(R) = +1`) minimizing RMSD between
/// corresponding 3D points `mobile` onto `reference` using Horn's quaternion method.
pub fn kabsch_align(reference: &[[f64; 3]], mobile: &[[f64; 3]]) -> Result<KabschSolution, CoreError> {
    validate_point_pairs(reference, mobile)?;
    let c_ref = mean_centroid(reference);
    let c_mob = mean_centroid(mobile);

    let mut s = [[0.0_f64; 3]; 3];
    for (r_pt, m_pt) in reference.iter().zip(mobile.iter()) {
        let q = [
            r_pt[0] - c_ref[0],
            r_pt[1] - c_ref[1],
            r_pt[2] - c_ref[2],
        ];
        let p = [
            m_pt[0] - c_mob[0],
            m_pt[1] - c_mob[1],
            m_pt[2] - c_mob[2],
        ];
        for (a, &pa) in p.iter().enumerate() {
            for (b, &qb) in q.iter().enumerate() {
                s[a][b] += pa * qb;
            }
        }
    }

    let (sxx, sxy, sxz) = (s[0][0], s[0][1], s[0][2]);
    let (syx, syy, syz) = (s[1][0], s[1][1], s[1][2]);
    let (szx, szy, szz) = (s[2][0], s[2][1], s[2][2]);

    let horn = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    let quat = solve_symmetric_4x4_max_eigenvector(horn);
    let rotation = quaternion_to_rotation(quat);
    let rc_mob = apply_rigid_transform(&rotation, &[0.0, 0.0, 0.0], c_mob);
    let translation = [
        c_ref[0] - rc_mob[0],
        c_ref[1] - rc_mob[1],
        c_ref[2] - rc_mob[2],
    ];

    let mut sq_sum = 0.0_f64;
    for (r_pt, m_pt) in reference.iter().zip(mobile.iter()) {
        let moved = apply_rigid_transform(&rotation, &translation, *m_pt);
        let dx = moved[0] - r_pt[0];
        let dy = moved[1] - r_pt[1];
        let dz = moved[2] - r_pt[2];
        sq_sum += dx * dx + dy * dy + dz * dz;
    }
    let rmsd = (sq_sum / reference.len() as f64).sqrt();

    Ok(KabschSolution {
        rotation,
        translation,
        rmsd,
    })
}

const AA_ORDER: &[u8; 20] = b"ARNDCQEGHILKMFPSTWYV";

// Standard NCBI BLOSUM62 integer substitution matrix indexed by `AA_ORDER`.
#[rustfmt::skip]
const BLOSUM62: [[i32; 20]; 20] = [
    // A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    [  4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0 ], // A
    [ -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3 ], // R
    [ -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3 ], // N
    [ -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3 ], // D
    [  0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1 ], // C
    [ -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2 ], // Q
    [ -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2 ], // E
    [  0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3 ], // G
    [ -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3 ], // H
    [ -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3 ], // I
    [ -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1 ], // L
    [ -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2 ], // K
    [ -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1 ], // M
    [ -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1 ], // F
    [ -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2 ], // P
    [  1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2 ], // S
    [  0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0 ], // T
    [ -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3 ], // W
    [ -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1 ], // Y
    [  0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4 ], // V
];

fn aa_index(code1: &str) -> Option<usize> {
    let b = code1.as_bytes().first().copied()?.to_ascii_uppercase();
    AA_ORDER.iter().position(|&c| c == b)
}

fn blosum62_score(a: &str, b: &str) -> i32 {
    match (aa_index(a), aa_index(b)) {
        (Some(ia), Some(ib)) => BLOSUM62[ia][ib],
        _ if a == b => 1,
        _ => -1,
    }
}

#[derive(Debug, Clone)]
struct ResidueRecord {
    chain: String,
    res_seq: i32,
    ins_code: char,
    res_name: String,
    code1: String,
    n_coord: Option<[f64; 3]>,
    ca_coord: Option<[f64; 3]>,
    c_coord: Option<[f64; 3]>,
    o_coord: Option<[f64; 3]>,
    heavy_coords: Vec<[f64; 3]>,
}

fn extract_chain_residues(complex: &ParsedComplex) -> BTreeMap<String, Vec<ResidueRecord>> {
    let mut chains: BTreeMap<String, Vec<ResidueRecord>> = BTreeMap::new();
    let mut key_indices: BTreeMap<String, BTreeMap<(i32, char), usize>> = BTreeMap::new();

    for atom in &complex.protein_atoms {
        let key = (atom.id.res_seq, atom.id.ins_code);
        let chain_vec = chains.entry(atom.id.chain.clone()).or_default();
        let idx_map = key_indices.entry(atom.id.chain.clone()).or_default();

        let idx = if let Some(&existing) = idx_map.get(&key) {
            existing
        } else {
            let new_idx = chain_vec.len();
            chain_vec.push(ResidueRecord {
                chain: atom.id.chain.clone(),
                res_seq: atom.id.res_seq,
                ins_code: atom.id.ins_code,
                res_name: atom.id.res_name.clone(),
                code1: res3_to_code1(&atom.id.res_name).to_string(),
                n_coord: None,
                ca_coord: None,
                c_coord: None,
                o_coord: None,
                heavy_coords: Vec::new(),
            });
            idx_map.insert(key, new_idx);
            new_idx
        };

        let crystal = [
            f64::from(atom.x) + complex.centroid[0],
            f64::from(atom.y) + complex.centroid[1],
            f64::from(atom.z) + complex.centroid[2],
        ];
        let rec = &mut chain_vec[idx];
        rec.heavy_coords.push(crystal);
        match atom.id.atom_name.as_str() {
            "N" if rec.n_coord.is_none() => rec.n_coord = Some(crystal),
            "CA" if rec.ca_coord.is_none() => rec.ca_coord = Some(crystal),
            "C" if rec.c_coord.is_none() => rec.c_coord = Some(crystal),
            "O" if rec.o_coord.is_none() => rec.o_coord = Some(crystal),
            _ => {}
        }
    }

    chains
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DpState {
    Match = 0,
    GapMob = 1,
    GapRef = 2,
}

#[derive(Debug, Clone)]
struct AlignedSequencePlan {
    score: i32,
    pairs: Vec<(usize, usize)>,
}

fn align_residue_sequences(ref_res: &[ResidueRecord], mob_res: &[ResidueRecord]) -> AlignedSequencePlan {
    let n = ref_res.len();
    let m = mob_res.len();
    let stride = m + 1;
    let neg_inf = i32::MIN / 4;

    let mut dp_m = vec![neg_inf; (n + 1) * stride];
    let mut dp_ix = vec![neg_inf; (n + 1) * stride];
    let mut dp_iy = vec![neg_inf; (n + 1) * stride];
    let mut bt_m = vec![0u8; (n + 1) * stride];
    let mut bt_ix = vec![0u8; (n + 1) * stride];
    let mut bt_iy = vec![0u8; (n + 1) * stride];

    dp_m[0] = 0;
    for i in 1..=n {
        dp_ix[i * stride] = GAP_OPEN_PENALTY + (i as i32) * GAP_EXTEND_PENALTY;
        bt_ix[i * stride] = if i == 1 { DpState::Match as u8 } else { DpState::GapMob as u8 };
    }
    for j in 1..=m {
        dp_iy[j] = GAP_OPEN_PENALTY + (j as i32) * GAP_EXTEND_PENALTY;
        bt_iy[j] = if j == 1 { DpState::Match as u8 } else { DpState::GapRef as u8 };
    }

    for i in 1..=n {
        for j in 1..=m {
            let idx = i * stride + j;
            let sub = blosum62_score(&ref_res[i - 1].code1, &mob_res[j - 1].code1);

            let prev_m_idx = (i - 1) * stride + (j - 1);
            let mut best_prev = dp_m[prev_m_idx];
            let mut best_prev_state = DpState::Match as u8;
            if dp_ix[prev_m_idx] > best_prev {
                best_prev = dp_ix[prev_m_idx];
                best_prev_state = DpState::GapMob as u8;
            }
            if dp_iy[prev_m_idx] > best_prev {
                best_prev = dp_iy[prev_m_idx];
                best_prev_state = DpState::GapRef as u8;
            }
            dp_m[idx] = best_prev + sub;
            bt_m[idx] = best_prev_state;

            let up_idx = (i - 1) * stride + j;
            let open_x = dp_m[up_idx] + GAP_OPEN_PENALTY + GAP_EXTEND_PENALTY;
            let open_yx = dp_iy[up_idx] + GAP_OPEN_PENALTY + GAP_EXTEND_PENALTY;
            let ext_x = dp_ix[up_idx] + GAP_EXTEND_PENALTY;
            if ext_x >= open_x && ext_x >= open_yx {
                dp_ix[idx] = ext_x;
                bt_ix[idx] = DpState::GapMob as u8;
            } else if open_x >= open_yx {
                dp_ix[idx] = open_x;
                bt_ix[idx] = DpState::Match as u8;
            } else {
                dp_ix[idx] = open_yx;
                bt_ix[idx] = DpState::GapRef as u8;
            }

            let left_idx = i * stride + (j - 1);
            let open_y = dp_m[left_idx] + GAP_OPEN_PENALTY + GAP_EXTEND_PENALTY;
            let open_xy = dp_ix[left_idx] + GAP_OPEN_PENALTY + GAP_EXTEND_PENALTY;
            let ext_y = dp_iy[left_idx] + GAP_EXTEND_PENALTY;
            if ext_y >= open_y && ext_y >= open_xy {
                dp_iy[idx] = ext_y;
                bt_iy[idx] = DpState::GapRef as u8;
            } else if open_y >= open_xy {
                dp_iy[idx] = open_y;
                bt_iy[idx] = DpState::Match as u8;
            } else {
                dp_iy[idx] = open_xy;
                bt_iy[idx] = DpState::GapMob as u8;
            }
        }
    }

    let end_idx = n * stride + m;
    let mut best_score = dp_m[end_idx];
    let mut state = DpState::Match;
    if dp_ix[end_idx] > best_score {
        best_score = dp_ix[end_idx];
        state = DpState::GapMob;
    }
    if dp_iy[end_idx] > best_score {
        best_score = dp_iy[end_idx];
        state = DpState::GapRef;
    }

    let mut pairs = Vec::new();
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        let idx = i * stride + j;
        match state {
            DpState::Match => {
                if i == 0 || j == 0 {
                    break;
                }
                pairs.push((i - 1, j - 1));
                state = match bt_m[idx] {
                    1 => DpState::GapMob,
                    2 => DpState::GapRef,
                    _ => DpState::Match,
                };
                i -= 1;
                j -= 1;
            }
            DpState::GapMob => {
                if i == 0 {
                    break;
                }
                state = match bt_ix[idx] {
                    1 => DpState::GapMob,
                    2 => DpState::GapRef,
                    _ => DpState::Match,
                };
                i -= 1;
            }
            DpState::GapRef => {
                if j == 0 {
                    break;
                }
                state = match bt_iy[idx] {
                    1 => DpState::GapMob,
                    2 => DpState::GapRef,
                    _ => DpState::Match,
                };
                j -= 1;
            }
        }
    }
    pairs.reverse();

    AlignedSequencePlan {
        score: best_score,
        pairs,
    }
}

fn ca_count(residues: &[ResidueRecord]) -> usize {
    residues.iter().filter(|r| r.ca_coord.is_some()).count()
}

fn clean_opt_chain(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|s| !s.is_empty())
}

fn select_chain_pair(
    ref_chains: &BTreeMap<String, Vec<ResidueRecord>>,
    mob_chains: &BTreeMap<String, Vec<ResidueRecord>>,
    req: &SuperposeRequest,
) -> Result<(String, String, AlignedSequencePlan), CoreError> {
    let ref_override = clean_opt_chain(req.reference_chain.as_deref());
    let mob_override = clean_opt_chain(req.mobile_chain.as_deref());

    let ref_candidates: Vec<&String> = if let Some(ch) = ref_override {
        let residues = ref_chains.get(ch).ok_or_else(|| {
            CoreError::InvalidSuperpose(format!(
                "reference chain {ch:?} not found in {}",
                req.reference_id
            ))
        })?;
        if ca_count(residues) < 3 {
            return Err(CoreError::InvalidSuperpose(format!(
                "reference chain {ch:?} has fewer than 3 CA residues"
            )));
        }
        vec![ref_chains.keys().find(|k| k.as_str() == ch).unwrap()]
    } else {
        ref_chains
            .iter()
            .filter(|(_, res)| ca_count(res) >= 3)
            .map(|(k, _)| k)
            .collect()
    };

    let mob_candidates: Vec<&String> = if let Some(ch) = mob_override {
        let residues = mob_chains.get(ch).ok_or_else(|| {
            CoreError::InvalidSuperpose(format!(
                "mobile chain {ch:?} not found in {}",
                req.mobile_id
            ))
        })?;
        if ca_count(residues) < 3 {
            return Err(CoreError::InvalidSuperpose(format!(
                "mobile chain {ch:?} has fewer than 3 CA residues"
            )));
        }
        vec![mob_chains.keys().find(|k| k.as_str() == ch).unwrap()]
    } else {
        mob_chains
            .iter()
            .filter(|(_, res)| ca_count(res) >= 3)
            .map(|(k, _)| k)
            .collect()
    };

    if ref_candidates.is_empty() {
        return Err(CoreError::InvalidSuperpose(format!(
            "reference complex {:?} has no protein chain with >= 3 CA residues",
            req.reference_id
        )));
    }
    if mob_candidates.is_empty() {
        return Err(CoreError::InvalidSuperpose(format!(
            "mobile complex {:?} has no protein chain with >= 3 CA residues",
            req.mobile_id
        )));
    }

    let mut best: Option<(String, String, AlignedSequencePlan, usize)> = None;
    for r_ch in ref_candidates {
        for m_ch in &mob_candidates {
            let r_list = &ref_chains[r_ch];
            let m_list = &mob_chains[*m_ch];
            let plan = align_residue_sequences(r_list, m_list);
            let ca_pairs = plan
                .pairs
                .iter()
                .filter(|&&(ri, mi)| r_list[ri].ca_coord.is_some() && m_list[mi].ca_coord.is_some())
                .count();
            if ca_pairs < 3 {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((br, bm, bplan, bpairs)) => {
                    (plan.score, ca_pairs) > (bplan.score, *bpairs)
                        || ((plan.score, ca_pairs) == (bplan.score, *bpairs)
                            && (r_ch.as_str(), m_ch.as_str()) < (br.as_str(), bm.as_str()))
                }
            };
            if replace {
                best = Some((r_ch.clone(), (*m_ch).clone(), plan, ca_pairs));
            }
        }
    }

    best.map(|(r_ch, m_ch, plan, _)| (r_ch, m_ch, plan))
        .ok_or_else(|| {
            CoreError::InvalidSuperpose(format!(
                "no chain pair between {} and {} shares at least 3 aligned CA residues",
                req.reference_id, req.mobile_id
            ))
        })
}

fn residue_within_pocket_5a(res: &ResidueRecord, target_coords: &[[f64; 3]]) -> bool {
    for atom_xyz in &res.heavy_coords {
        for t in target_coords {
            let dx = atom_xyz[0] - t[0];
            let dy = atom_xyz[1] - t[1];
            let dz = atom_xyz[2] - t[2];
            if dx * dx + dy * dy + dz * dz <= POCKET_RADIUS_SQ {
                return true;
            }
        }
    }
    false
}

fn collect_pocket_targets_crystal(
    core: &StudioCore,
    ref_complex: &ParsedComplex,
    ref_aux: &ReceptorAuxData,
    req: &SuperposeRequest,
) -> Result<Vec<[f64; 3]>, CoreError> {
    let active_lig = resolve_active_ligand(
        core,
        ref_complex,
        req.reference_ligand_id.as_deref(),
        req.reference_centered_ligand_coords.as_deref(),
    )?;
    if !active_lig.is_empty() {
        return Ok(active_lig
            .iter()
            .map(|a| {
                [
                    f64::from(a.x) + ref_complex.centroid[0],
                    f64::from(a.y) + ref_complex.centroid[1],
                    f64::from(a.z) + ref_complex.centroid[2],
                ]
            })
            .collect());
    }

    let metals = aux_metals_to_parsed_atoms(ref_aux);
    if !metals.is_empty() {
        return Ok(metals
            .iter()
            .map(|a| {
                [
                    f64::from(a.x) + ref_complex.centroid[0],
                    f64::from(a.y) + ref_complex.centroid[1],
                    f64::from(a.z) + ref_complex.centroid[2],
                ]
            })
            .collect());
    }

    Err(CoreError::InvalidSuperpose(format!(
        "Pocket 5 A superposition requires a bound ligand or coordinated metal in reference complex {:?}",
        req.reference_id
    )))
}

struct MatchedPair<'a> {
    ref_res: &'a ResidueRecord,
    mob_res: &'a ResidueRecord,
    ref_ca: [f64; 3],
    mob_ca: [f64; 3],
    identical: bool,
    active: bool,
}

fn collect_fit_points(pairs: &[MatchedPair<'_>], mode: SuperposeMode) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut ref_pts = Vec::new();
    let mut mob_pts = Vec::new();
    for pair in pairs.iter().filter(|p| p.active) {
        match mode {
            SuperposeMode::CaSequence | SuperposeMode::Pocket5A => {
                ref_pts.push(pair.ref_ca);
                mob_pts.push(pair.mob_ca);
            }
            SuperposeMode::Backbone => {
                let mut added_backbone = 0usize;
                for (r_opt, m_opt) in [
                    (pair.ref_res.n_coord, pair.mob_res.n_coord),
                    (pair.ref_res.ca_coord, pair.mob_res.ca_coord),
                    (pair.ref_res.c_coord, pair.mob_res.c_coord),
                    (pair.ref_res.o_coord, pair.mob_res.o_coord),
                ] {
                    if let (Some(rp), Some(mp)) = (r_opt, m_opt) {
                        ref_pts.push(rp);
                        mob_pts.push(mp);
                        added_backbone += 1;
                    }
                }
                if added_backbone == 0 {
                    ref_pts.push(pair.ref_ca);
                    mob_pts.push(pair.mob_ca);
                }
            }
        }
    }
    (ref_pts, mob_pts)
}

#[inline]
fn dist_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn run_iterative_pruning(
    pairs: &mut [MatchedPair<'_>],
    mode: SuperposeMode,
    iterative_prune: bool,
    cutoff: f32,
) -> Result<(KabschSolution, usize), CoreError> {
    let (init_ref, init_mob) = collect_fit_points(pairs, mode);
    let mut solution = kabsch_align(&init_ref, &init_mob)?;
    let mut fitted_atom_pairs = init_ref.len();

    if !iterative_prune {
        return Ok((solution, fitted_atom_pairs));
    }

    let cutoff_f64 = f64::from(cutoff);
    let min_keep = (pairs.len() / 3).max(3);

    for _ in 0..MAX_PRUNE_ROUNDS {
        let mut exceeding: Vec<(usize, f64)> = pairs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.active)
            .filter_map(|(idx, p)| {
                let moved = apply_rigid_transform(&solution.rotation, &solution.translation, p.mob_ca);
                let d = dist_3d(p.ref_ca, moved);
                (d > cutoff_f64).then_some((idx, d))
            })
            .collect();

        if exceeding.is_empty() {
            break;
        }

        let active_count = pairs.iter().filter(|p| p.active).count();
        if active_count <= min_keep {
            break;
        }

        exceeding.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max_drop_room = active_count - min_keep;
        let round_cap = ((active_count as f64) * 0.10).ceil() as usize;
        let drop_n = exceeding.len().min(round_cap.max(1)).min(max_drop_room);
        if drop_n == 0 {
            break;
        }

        for &(idx, _) in exceeding.iter().take(drop_n) {
            pairs[idx].active = false;
        }

        let (fit_ref, fit_mob) = collect_fit_points(pairs, mode);
        solution = kabsch_align(&fit_ref, &fit_mob)?;
        fitted_atom_pairs = fit_ref.len();
    }

    Ok((solution, fitted_atom_pairs))
}

fn compute_tm_score(pairs: &[MatchedPair<'_>], solution: &KabschSolution, ref_chain_len: usize) -> f32 {
    if ref_chain_len == 0 || pairs.is_empty() {
        return 0.0;
    }
    let l_target = ref_chain_len as f64;
    let d0 = if ref_chain_len <= 15 {
        0.5
    } else {
        (1.24 * (l_target - 15.0).cbrt() - 1.8).max(0.5)
    };
    let mut sum = 0.0_f64;
    for pair in pairs {
        let moved = apply_rigid_transform(&solution.rotation, &solution.translation, pair.mob_ca);
        let d = dist_3d(pair.ref_ca, moved);
        sum += 1.0 / (1.0 + (d / d0) * (d / d0));
    }
    ((sum / l_target).clamp(0.0, 1.0)) as f32
}

fn format_pdb_atom_name(name: &str, elem: &str) -> String {
    let trimmed = name.trim();
    if trimmed.len() >= 4 {
        trimmed.chars().take(4).collect()
    } else if elem.trim().len() >= 2 {
        format!("{trimmed:<4}")
    } else {
        format!(" {trimmed:<3}")
    }
}

fn push_pdb_atom_line(
    out: &mut String,
    serial: i32,
    rec_kind: &str,
    atom: &ParsedAtom,
    crystal_coords: [f64; 3],
) {
    let atom_name_col = format_pdb_atom_name(&atom.id.atom_name, &atom.elem);
    let res_name_col: String = atom.id.res_name.trim().chars().take(3).collect();
    let chain_char = atom.id.chain.chars().next().unwrap_or('A');
    let res_seq = atom.id.res_seq.clamp(-999, 9999);
    let ins = if atom.id.ins_code == '\0' { ' ' } else { atom.id.ins_code };
    let elem_col: String = atom.elem.trim().chars().take(2).collect();
    let serial_clamped = serial.clamp(1, 99_999);

    let _ = writeln!(
        out,
        "{rec_kind:<6}{serial_clamped:>5} {atom_name_col:<4} {res_name_col:>3} {chain_char}{res_seq:>4}{ins}   {x:>8.3}{y:>8.3}{z:>8.3}  1.00 20.00          {elem_col:>2}",
        x = crystal_coords[0],
        y = crystal_coords[1],
        z = crystal_coords[2],
    );
}

fn append_secondary_structure_headers(
    out: &mut String,
    helices: &[SecondaryStructureSpan],
    sheets: &[SecondaryStructureSpan],
) {
    for (idx, h) in helices.iter().enumerate() {
        let ch = h.chain.chars().next().unwrap_or('A');
        let ser = (idx + 1).min(999);
        let tag = (idx % 99) + 1;
        let len = (h.end - h.start + 1).clamp(1, 99999);
        let _ = writeln!(
            out,
            "HELIX  {ser:>3} H{tag:02} ALA {ch} {start:>4}  ALA {ch} {end:>4}  1{len:>35}",
            start = h.start.clamp(-999, 9999),
            end = h.end.clamp(-999, 9999),
        );
    }
    for (idx, s) in sheets.iter().enumerate() {
        let ch = s.chain.chars().next().unwrap_or('A');
        let str_num = (idx + 1).min(999);
        let tag = (idx % 99) + 1;
        let _ = writeln!(
            out,
            "SHEET  {str_num:>3} S{tag:02} 1 ALA {ch}{start:>4}  ALA {ch}{end:>4}  0",
            start = s.start.clamp(-999, 9999),
            end = s.end.clamp(-999, 9999),
        );
    }
}

fn serialize_aligned_pdb(
    req: &SuperposeRequest,
    ref_chain: &str,
    mob_chain: &str,
    mob_complex: &ParsedComplex,
    mob_aux: &ReceptorAuxData,
    solution: &KabschSolution,
) -> String {
    let mut out = String::with_capacity(mob_complex.protein_atoms.len() * 82 + 1024);
    let mode_label = match req.mode {
        SuperposeMode::CaSequence => "ca_sequence",
        SuperposeMode::Backbone => "backbone",
        SuperposeMode::Pocket5A => "pocket_5a",
    };
    let _ = writeln!(
        out,
        "REMARK   1 GENERATED BY KITE STUDIO SUPERPOSE ({mode_label}: {}:{} -> {}:{})",
        req.mobile_id, mob_chain, req.reference_id, ref_chain
    );

    append_secondary_structure_headers(&mut out, &mob_complex.helices, &mob_complex.sheets);

    let transform_centered = |x: f64, y: f64, z: f64| -> [f64; 3] {
        let crystal = [
            x + mob_complex.centroid[0],
            y + mob_complex.centroid[1],
            z + mob_complex.centroid[2],
        ];
        apply_rigid_transform(&solution.rotation, &solution.translation, crystal)
    };

    let mut serial = 1_i32;
    let mut prev_chain: Option<&str> = None;
    let mut last_protein_meta: Option<(&ParsedAtom, i32)> = None;

    for atom in &mob_complex.protein_atoms {
        if let Some(prev) = prev_chain {
            if prev != atom.id.chain {
                if let Some((last_atom, last_ser)) = last_protein_meta {
                    let ch = last_atom.id.chain.chars().next().unwrap_or('A');
                    let _ = writeln!(
                        out,
                        "TER   {:>5}      {:>3} {ch}{:>4}{}",
                        last_ser.clamp(1, 99_999),
                        last_atom.id.res_name.trim().chars().take(3).collect::<String>(),
                        last_atom.id.res_seq.clamp(-999, 9999),
                        if last_atom.id.ins_code == '\0' { ' ' } else { last_atom.id.ins_code },
                    );
                    serial += 1;
                }
            }
        }
        let moved = transform_centered(f64::from(atom.x), f64::from(atom.y), f64::from(atom.z));
        push_pdb_atom_line(&mut out, serial, "ATOM", atom, moved);
        prev_chain = Some(atom.id.chain.as_str());
        last_protein_meta = Some((atom, serial));
        serial += 1;
    }

    if let Some((last_atom, last_ser)) = last_protein_meta {
        let ch = last_atom.id.chain.chars().next().unwrap_or('A');
        let _ = writeln!(
            out,
            "TER   {:>5}      {:>3} {ch}{:>4}{}",
            last_ser.clamp(1, 99_999),
            last_atom.id.res_name.trim().chars().take(3).collect::<String>(),
            last_atom.id.res_seq.clamp(-999, 9999),
            if last_atom.id.ins_code == '\0' { ' ' } else { last_atom.id.ins_code },
        );
        serial += 1;
    }

    let mut seen_het: BTreeSet<(String, i32, String, String)> = BTreeSet::new();
    for atom in &mob_complex.ligand_atoms {
        let moved = transform_centered(atom.x as f64, f64::from(atom.y), f64::from(atom.z));
        push_pdb_atom_line(&mut out, serial, "HETATM", atom, moved);
        seen_het.insert((
            atom.id.chain.clone(),
            atom.id.res_seq,
            atom.id.res_name.clone(),
            atom.id.atom_name.clone(),
        ));
        serial += 1;
    }

    for aux_atom in mob_aux
        .cofactor_atoms
        .iter()
        .chain(mob_aux.metal_atoms.iter())
    {
        let key = (
            aux_atom.chain.clone(),
            aux_atom.res_seq,
            aux_atom.res_name.clone(),
            aux_atom.atom_name.clone(),
        );
        if !seen_het.insert(key) {
            continue;
        }
        let dummy = ParsedAtom {
            id: crate::CanonicalAtomId {
                model: aux_atom.model,
                chain: aux_atom.chain.clone(),
                res_seq: aux_atom.res_seq,
                ins_code: aux_atom.ins_code,
                res_name: aux_atom.res_name.clone(),
                atom_name: aux_atom.atom_name.clone(),
                alt_loc: ' ',
            },
            serial: aux_atom.serial,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            elem: aux_atom.elem.clone(),
            is_hetatm: true,
        };
        let moved = transform_centered(aux_atom.x, aux_atom.y, aux_atom.z);
        push_pdb_atom_line(&mut out, serial, "HETATM", &dummy, moved);
        serial += 1;
    }

    out.push_str("END\n");
    out
}

/// Aligns a mobile protein complex onto a reference complex using BLOSUM62 sequence
/// alignment and iterative Horn/Kabsch rigid-body superposition.
pub fn superpose_complexes(
    core: &StudioCore,
    req: &SuperposeRequest,
) -> Result<SuperposeResult, CoreError> {
    if !req.prune_cutoff_angstrom.is_finite()
        || req.prune_cutoff_angstrom < MIN_PRUNE_CUTOFF
        || req.prune_cutoff_angstrom > MAX_PRUNE_CUTOFF
    {
        return Err(CoreError::InvalidSuperpose(format!(
            "prune_cutoff_angstrom must be between {MIN_PRUNE_CUTOFF} and {MAX_PRUNE_CUTOFF} A, got {}",
            req.prune_cutoff_angstrom
        )));
    }

    let ref_bundle = core.load_receptor_bundle(&req.reference_id)?;
    let mob_bundle = core.load_receptor_bundle(&req.mobile_id)?;

    let ref_chains = extract_chain_residues(&ref_bundle.complex);
    let mob_chains = extract_chain_residues(&mob_bundle.complex);

    let (ref_chain, mob_chain, seq_plan) = select_chain_pair(&ref_chains, &mob_chains, req)?;
    let ref_residues = &ref_chains[&ref_chain];
    let mob_residues = &mob_chains[&mob_chain];

    let pocket_targets = if req.mode == SuperposeMode::Pocket5A {
        Some(collect_pocket_targets_crystal(
            core,
            &ref_bundle.complex,
            &ref_bundle.aux,
            req,
        )?)
    } else {
        None
    };

    let mut matched_pairs: Vec<MatchedPair<'_>> = Vec::new();
    for &(ri, mi) in &seq_plan.pairs {
        let rr = &ref_residues[ri];
        let mr = &mob_residues[mi];
        let (Some(ref_ca), Some(mob_ca)) = (rr.ca_coord, mr.ca_coord) else {
            continue;
        };
        if let Some(targets) = &pocket_targets {
            if !residue_within_pocket_5a(rr, targets) {
                continue;
            }
        }
        matched_pairs.push(MatchedPair {
            ref_res: rr,
            mob_res: mr,
            ref_ca,
            mob_ca,
            identical: rr.code1 == mr.code1 && rr.code1 != "X",
            active: true,
        });
    }

    if matched_pairs.len() < 3 {
        return Err(CoreError::InvalidSuperpose(format!(
            "mode {:?} yielded only {} matched residue pairs (minimum 3 required)",
            req.mode,
            matched_pairs.len()
        )));
    }

    let (solution, fitted_atom_pairs) = run_iterative_pruning(
        &mut matched_pairs,
        req.mode,
        req.iterative_prune,
        req.prune_cutoff_angstrom,
    )?;

    let mut ca_sq_all = 0.0_f64;
    let mut identical_count = 0_usize;
    let mut pruned_count = 0_usize;
    let mut wire_pairs = Vec::with_capacity(matched_pairs.len());

    for pair in &matched_pairs {
        let moved = apply_rigid_transform(&solution.rotation, &solution.translation, pair.mob_ca);
        let d = dist_3d(pair.ref_ca, moved);
        ca_sq_all += d * d;
        if pair.identical {
            identical_count += 1;
        }
        if !pair.active {
            pruned_count += 1;
        }
        wire_pairs.push(SuperposeResiduePair {
            ref_chain: pair.ref_res.chain.clone(),
            ref_res_seq: pair.ref_res.res_seq,
            ref_ins_code: pair.ref_res.ins_code.to_string(),
            ref_res_name: pair.ref_res.res_name.clone(),
            ref_code1: pair.ref_res.code1.clone(),
            mob_chain: pair.mob_res.chain.clone(),
            mob_res_seq: pair.mob_res.res_seq,
            mob_ins_code: pair.mob_res.ins_code.to_string(),
            mob_res_name: pair.mob_res.res_name.clone(),
            mob_code1: pair.mob_res.code1.clone(),
            ca_distance_angstrom: d as f32,
            included_in_fit: pair.active,
            identical: pair.identical,
            ref_ca_coords: [
                pair.ref_ca[0] as f32,
                pair.ref_ca[1] as f32,
                pair.ref_ca[2] as f32,
            ],
        });
    }

    let all_pairs_rmsd = (ca_sq_all / matched_pairs.len() as f64).sqrt() as f32;
    let tm_score = compute_tm_score(&matched_pairs, &solution, ref_residues.len());
    let seq_identity_pct = (identical_count as f64 * 100.0 / matched_pairs.len() as f64) as f32;

    let mut warnings = Vec::new();
    if seq_identity_pct < 20.0 {
        warnings.push(format!(
            "Low sequence identity ({seq_identity_pct:.1}%) across {}:{} -> {}:{}; inspect structural alignment carefully.",
            req.mobile_id, mob_chain, req.reference_id, ref_chain
        ));
    }

    let aligned_pdb_text = serialize_aligned_pdb(
        req,
        &ref_chain,
        &mob_chain,
        &mob_bundle.complex,
        &mob_bundle.aux,
        &solution,
    );

    Ok(SuperposeResult {
        reference_id: ref_bundle.complex.summary.id,
        mobile_id: mob_bundle.complex.summary.id,
        reference_chain: ref_chain,
        mobile_chain: mob_chain,
        mode: req.mode,
        rotation: solution.rotation,
        translation: solution.translation,
        rmsd_angstrom: solution.rmsd as f32,
        all_pairs_rmsd_angstrom: all_pairs_rmsd,
        tm_score,
        seq_identity_pct,
        aligned_residues: matched_pairs.len(),
        pruned_residues: pruned_count,
        fitted_atom_pairs,
        ref_chain_length: ref_residues.len(),
        mob_chain_length: mob_residues.len(),
        iterative_prune: req.iterative_prune,
        prune_cutoff_angstrom: req.prune_cutoff_angstrom,
        pairs: wire_pairs,
        aligned_pdb_text,
        warnings,
    })
}
