//! One docking case: receptor PDB text, ligand SDF text and a box in, a [`Problem`] the GA can run out.
//! Port of `fastscore.GridScorer.__init__`, `chromosome.nb_args` / `ChromSpec` and `ga_core.GAProblem.build`.

use super::grid::{build_grids, grid_geometry, protein_sites, GRID_PAD, GRID_SPACING};
use super::ligand::{prepare_ligand_with, PreparedLigand, ACCEPTOR, DONACC, NONPOLAR};
use super::mol::V3;
use super::receptor::{Receptor, ReceptorStats};
use crate::decode::DecodeArgs;
use crate::score::Scorer;
use crate::Problem;

/// Axis-aligned docking box.
#[derive(Clone, Copy, Debug)]
pub struct BoxSpec {
    pub center: V3,
    pub size: V3,
}

#[derive(Clone, Copy, Debug)]
pub struct PrepOptions {
    /// Keep crystallographic waters as protein atoms (the product does not).
    pub keep_waters: bool,
    /// Add hydroxyl and thiol hydrogen rotors to the torsion tree (own rule; ignored with `meeko_tree`).
    pub hydroxyl_rotors: bool,
    /// Build the torsion tree like the original KITE-GA input (Meeko `rigid_macrocycles=True` PDBQT tree).
    pub meeko_tree: bool,
}

impl Default for PrepOptions {
    fn default() -> Self {
        Self { keep_waters: false, hydroxyl_rotors: true, meeko_tree: true }
    }
}

/// Reported with every run so an unusual input is visible in `run.json`.
#[derive(Clone, Debug)]
pub struct PrepStats {
    pub receptor: ReceptorStats,
    pub grid_nodes: usize,
    pub grid_seconds: f64,
    pub n_torsions: usize,
    pub n_heavy_torsions: usize,
    pub n_clash_pairs: usize,
    pub don_targets: usize,
    pub acc_targets: usize,
    pub hyd_targets: usize,
    pub use_hyd: bool,
}

pub struct PreparedCase {
    pub ligand: PreparedLigand,
    pub receptor: Receptor,
    pub problem: Problem,
    pub stats: PrepStats,
}

/// Jones 1997: below five mappable polar features the hydrophobic mapping joins the chromosome.
const POLAR_MIN: usize = 5;

fn csr(rows: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    let mut ptr = Vec::with_capacity(rows.len() + 1);
    let mut idx = Vec::new();
    ptr.push(0);
    for r in rows {
        idx.extend_from_slice(r);
        ptr.push(idx.len());
    }
    (ptr, idx)
}

pub fn prepare_case(
    receptor_pdb: &str,
    ligand_sdf: &str,
    bx: &BoxSpec,
    opt: &PrepOptions,
) -> Result<PreparedCase, String> {
    let ligand = prepare_ligand_with(ligand_sdf, opt.hydroxyl_rotors, opt.meeko_tree)?;
    let receptor = Receptor::from_pdb(receptor_pdb, opt.keep_waters)?;
    build_case(receptor, ligand, bx)
}

/// Use the archived coordinates and AutoDock types, with the existing Tripos torsion potential.
pub fn prepare_case_pdbqt(
    receptor_pdbqt: &str,
    ligand_sdf: &str,
    bx: &BoxSpec,
) -> Result<PreparedCase, String> {
    build_case(
        Receptor::from_pdbqt(receptor_pdbqt)?,
        prepare_ligand_with(ligand_sdf, false, true)?,
        bx,
    )
}

/// Use archived receptor preparation and derive an MMFF94 torsion table from the input SDF.
#[cfg(feature = "mmff94")]
pub fn prepare_case_mmff94(
    receptor_pdbqt: &str,
    ligand_sdf: &str,
    bx: &BoxSpec,
) -> Result<PreparedCase, String> {
    build_case(
        Receptor::from_pdbqt(receptor_pdbqt)?,
        super::ligand::prepare_ligand_mmff94(ligand_sdf)?,
        bx,
    )
}

/// Build the original GA problem from its prepared files, including ordered ligand branches.
#[cfg(feature = "mmff94")]
pub fn prepare_case_archived_mmff94(
    receptor_pdbqt: &str,
    ligand_sdf: &str,
    ligand_pdbqt: &str,
    bx: &BoxSpec,
) -> Result<PreparedCase, String> {
    build_case(
        Receptor::from_pdbqt(receptor_pdbqt)?,
        super::ligand::prepare_archived_ligand_mmff94(ligand_sdf, ligand_pdbqt)?,
        bx,
    )
}

/// Use raw PDB receptor normalization and derive an MMFF94 torsion table from the input SDF.
#[cfg(feature = "mmff94")]
pub fn prepare_case_raw_mmff94(
    receptor_pdb: &str,
    ligand_sdf: &str,
    bx: &BoxSpec,
    opt: &PrepOptions,
) -> Result<PreparedCase, String> {
    build_case(
        Receptor::from_pdb(receptor_pdb, opt.keep_waters)?,
        super::ligand::prepare_ligand_mmff94(ligand_sdf)?,
        bx,
    )
}

fn build_case(receptor: Receptor, ligand: PreparedLigand, bx: &BoxSpec) -> Result<PreparedCase, String> {
    if bx.size.iter().any(|&s| !(s.is_finite() && s > 0.0)) || bx.center.iter().any(|c| !c.is_finite()) {
        return Err("the docking box must have finite positive sizes".into());
    }
    let lo: V3 = [0, 1, 2].map(|d| bx.center[d] - bx.size[d] / 2.0);
    let hi: V3 = [0, 1, 2].map(|d| bx.center[d] + bx.size[d] / 2.0);
    let cov_lo: V3 = [0, 1, 2].map(|d| lo[d] - GRID_PAD);
    let cov_hi: V3 = [0, 1, 2].map(|d| hi[d] + GRID_PAD);

    let t0 = std::time::Instant::now();
    let (origin, shape) = grid_geometry(cov_lo, cov_hi, GRID_SPACING);
    let grids = build_grids(&receptor, origin, shape, GRID_SPACING);
    let grid_seconds = t0.elapsed().as_secs_f64();

    let lt = &ligand.types;
    let topo = &ligand.topology;
    let heavy = topo.heavy().to_vec();
    let root_heavy = if topo.root_heavy().is_empty() { topo.root().to_vec() } else { topo.root_heavy().to_vec() };
    let l_acc: Vec<usize> = (0..ligand.mol.len())
        .filter(|&i| lt.ptype[i] == ACCEPTOR || lt.ptype[i] == DONACC)
        .collect();
    let l_acc_o: Vec<usize> = l_acc.iter().copied().filter(|&a| ligand.mol.z(a) == 8).collect();
    let (l_nb_ptr, l_nb_idx) = csr(&lt.nb);
    let (p_nb_ptr, p_nb_idx) = csr(&receptor.neighbors);

    // Receptor features the scorer needs, kept when within 3.5 A of the coverage box.
    let margin = 3.5;
    let m_lo: V3 = [0, 1, 2].map(|d| cov_lo[d] - margin);
    let m_hi: V3 = [0, 1, 2].map(|d| cov_hi[d] + margin);
    let near = |p: V3| (0..3).all(|d| p[d] >= m_lo[d] && p[d] <= m_hi[d]);
    let rx = &receptor.xyz;
    let p_don: Vec<[usize; 2]> = receptor.donor_h.iter().copied().filter(|&[h, _]| near(rx[h])).collect();
    let p_acc_all: Vec<usize> = (0..rx.len())
        .filter(|&i| receptor.ptype[i] == ACCEPTOR || receptor.ptype[i] == DONACC)
        .collect();
    let p_acc: Vec<usize> = p_acc_all.iter().copied().filter(|&i| near(rx[i])).collect();
    let p_acc_o: Vec<usize> = p_acc_all
        .iter()
        .copied()
        .filter(|&i| receptor.elem[i] == "O")
        .filter(|&i| near(rx[i]))
        .collect();
    let cho_keep: Vec<usize> = (0..receptor.cho_c.len()).filter(|&t| near(receptor.cho_h_xyz[t])).collect();
    let eq14: Vec<usize> = receptor.eq14_metals().into_iter().filter(|&m| near(rx[m])).collect();
    let cp: Vec<(usize, V3)> = receptor.coord_points().into_iter().filter(|&(_, p)| near(p)).collect();

    let scorer = Scorer {
        heavy: heavy.clone(),
        cls: heavy.iter().map(|&a| lt.ptype[a] as usize).collect(),
        grids: grids.data.clone(),
        gdim: grids.dim,
        origin,
        h: GRID_SPACING,
        shape,
        cov_lo,
        cov_hi,
        lo,
        hi,
        root_heavy,
        l_acc: l_acc.clone(),
        l_acc_o,
        l_charge: lt.charge.iter().map(|&q| q as i64).collect(),
        l_nb_ptr,
        l_nb_idx,
        l_don: lt.donor_h.clone(),
        l_cho: lt.cho_h.clone(),
        p_xyz: rx.clone(),
        p_charge: receptor.charge.iter().map(|&q| q as i64).collect(),
        p_nb_ptr,
        p_nb_idx,
        p_don,
        p_acc,
        p_acc_o,
        p_cho_xyz: cho_keep.iter().map(|&t| receptor.cho_h_xyz[t]).collect(),
        p_cho_c: cho_keep.iter().map(|&t| receptor.cho_c[t]).collect(),
        eq14,
        cp_m: cp.iter().map(|&(m, _)| m).collect(),
        cp_xyz: cp.iter().map(|&(_, p)| p).collect(),
        clash_pairs: ligand.clash_pairs.clone(),
        clash_rc: ligand.clash_rc.clone(),
        tq: ligand.quads.clone(),
        phi0: ligand.phi0.clone(),
        ttab: ligand.torsion_table.clone(),
        // [w_hb, w_hb_ch, w_hb_cho, w_met, w_met_ch, w_tors, CLASH_W, W_CLASH, SITE_CONST] of model M5.
        w: [-3.0, 2.0, -3.0, -6.0, 2.0, 2.0, 50.0, 1.0, 50.0],
    };

    let sites = protein_sites(&receptor, &grids, lo, hi);
    let apolar: Vec<usize> = (0..ligand.mol.len()).filter(|&i| lt.ptype[i] == NONPOLAR).collect();
    let n_tors = ligand.rot_bonds.len();
    let n_acc = l_acc.len();
    let n_don = lt.donor_h.len();
    let n_map_polar =
        (if sites.don_pts.is_empty() { 0 } else { n_acc }) + (if sites.acc_pts.is_empty() { 0 } else { n_don });
    let use_hyd = n_map_polar < POLAR_MIN && !sites.hyd_pts.is_empty();
    let n_hyd = if use_hyd { apolar.len() } else { 0 };
    let decode = DecodeArgs {
        pose: topo.pose_arrays(),
        n_tors,
        o_acc: n_tors,
        n_acc,
        o_don: n_tors + n_acc,
        n_don,
        o_hyd: n_tors + n_acc + n_don,
        n_hyd,
        acc_idx: l_acc,
        don_h: lt.donor_h.clone(),
        apolar_idx: apolar,
        don_pts: sites.don_pts.clone(),
        acc_pts: sites.acc_pts.clone(),
        hyd_pts: sites.hyd_pts.clone(),
    };
    let problem = Problem::new(decode, scorer, &heavy)?;
    let stats = PrepStats {
        receptor: receptor.stats.clone(),
        grid_nodes: grids.data.len() / 4,
        grid_seconds,
        n_torsions: n_tors,
        n_heavy_torsions: ligand.tors_heavy.iter().filter(|&&h| h).count(),
        n_clash_pairs: ligand.clash_pairs.len(),
        don_targets: sites.don_pts.len(),
        acc_targets: sites.acc_pts.len(),
        hyd_targets: sites.hyd_pts.len(),
        use_hyd,
    };
    Ok(PreparedCase { ligand, receptor, problem, stats })
}
