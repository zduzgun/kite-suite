use crate::{
    cnn::Ensemble,
    parity::{Case, Pose, Scores, MODELS},
};
use kite3_voxel::{GridAtom, TOTAL_VOXELS};
use serde::Serialize;
use std::{fs, path::Path};

pub(crate) fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn receptor_atoms(pdb: &str) -> Result<Vec<GridAtom>, String> {
    let mut atoms = kite3_pdb_typing::type_receptor_pdb(pdb)?;
    use sha2::{Digest, Sha256};
    let key = format!("{:x}.map", Sha256::digest(pdb.as_bytes()));
    let path = std::env::current_exe().map_err(|e|e.to_string())?.with_file_name("receptor-channels").join(key);
    let map = std::fs::read_to_string(&path).map_err(|e|format!("Missing paper receptor data {} {e}",path.display()))?;
    for line in map.lines() {
        let cols: Vec<_> = line.split_whitespace().collect();
        if cols.len()!=4 { return Err("Invalid receptor entry".into()); }
        let idx:usize=cols[0].parse().map_err(|_|"Bad atom number")?;
        let at=atoms.get_mut(idx).ok_or("Bad atom index")?;
        let before:usize=cols[1].parse().map_err(|_|"Bad initial channel")?;
        if before != at.channel { return Err("Atom assignment mismatch".into()); }
        at.channel=cols[2].parse().map_err(|_|"Bad historical channel")?;
        at.radius=cols[3].parse().map_err(|_|"Bad radius")?;
    }
    if atoms.is_empty() {
        return Err("no supported receptor atoms in PDB".into());
    }
    Ok(atoms
        .into_iter()
        .map(|atom| GridAtom {
            xyz: atom.xyz,
            channel: atom.channel,
            radius: atom.radius,
        })
        .collect())
}

/// Receptor atoms typed from the prepared PDBQT, which is what original GNINA reads for the CNN.
pub(crate) fn receptor_atoms_pdbqt(pdbqt: &str) -> Result<Vec<GridAtom>, String> {
    let atoms = kite3_pdb_typing::type_receptor_pdbqt(pdbqt)?;
    if atoms.is_empty() {
        return Err("no supported receptor atoms in PDBQT".into());
    }
    Ok(atoms
        .into_iter()
        .map(|atom| GridAtom {
            xyz: atom.xyz,
            channel: atom.channel,
            radius: atom.radius,
        })
        .collect())
}

pub(crate) fn score(
    receptor: &[GridAtom],
    sdf: &str,
    case_id: &str,
    reference_layout: bool,
) -> Result<Scores, String> {
    let mut models = Ensemble::load().map_err(|e| format!("{e:#}"))?;
    score_with_progress(receptor, sdf, case_id, reference_layout, &mut models, 1, |_, _| {})
}

// Bound concurrent grids and the inference workspace on laptops and compute nodes.
const MAX_CPU_POSE_WORKERS: usize = 4;

pub(crate) fn cpu_pose_workers(cpu_budget: usize, pose_count: usize) -> usize {
    cpu_budget.min(pose_count).min(MAX_CPU_POSE_WORKERS)
}

/// Score independent CPU poses with one reusable grid per worker.
/// Consume scores on the calling thread in the original pose order.
pub(crate) fn for_each_cpu_pose<T: Sync, O: Send>(
    candidates: &[T],
    receptor: &[GridAtom],
    cpu_budget: usize,
    score: impl Fn(usize, &T, &mut PoseScratch) -> Result<O, String> + Sync,
    mut consume: impl FnMut(O),
) -> Result<(), String> {
    use rayon::prelude::*;
    let workers = cpu_pose_workers(cpu_budget, candidates.len());
    if candidates.is_empty() {
        return Ok(());
    }
    if workers <= 1 {
        let mut scratch = PoseScratch::new(receptor);
        for (i, candidate) in candidates.iter().enumerate() {
            consume(score(i, candidate, &mut scratch)?);
        }
        return Ok(());
    }

    let mut scratch: Vec<_> = (0..workers).map(|_| PoseScratch::new(receptor)).collect();
    for (batch_index, batch) in candidates.chunks(workers).enumerate() {
        let first = batch_index * workers;
        let results: Vec<_> = batch.par_iter().zip(scratch.par_iter_mut())
            .enumerate().map(|(i, (candidate, work))| score(first + i, candidate, work))
            .collect();
        for result in results {
            consume(result?);
        }
    }
    Ok(())
}

pub(crate) fn score_with_progress(
    receptor: &[GridAtom],
    sdf: &str,
    case_id: &str,
    reference_layout: bool,
    models: &mut Ensemble,
    cpu_budget: usize,
    on_pose: impl Fn(usize, usize),
) -> Result<Scores, String> {
    if case_id.trim().is_empty() {
        return Err("empty case ID".into());
    }
    let ligands = kite3_sdf_typing::parse_sdf(sdf)?;
    if ligands.is_empty() {
        return Err("no ligand poses in SDF".into());
    }
    let total = ligands.len();
    let mut poses = Vec::with_capacity(total);
    match models {
        Ensemble::Cpu(cpu) => for_each_cpu_pose(
            &ligands, receptor, cpu_budget,
            |i, ligand, scratch| scratch.score(i, ligand, reference_layout, |atoms, center, grid| {
                cpu.score_atoms(atoms, center, grid)
            }),
            |pose| {
                poses.push(pose);
                on_pose(poses.len(), total);
            },
        )?,
        #[cfg(feature = "cuda-cnn")]
        serial => {
            let mut scratch = PoseScratch::new(receptor);
            for (i, ligand) in ligands.iter().enumerate() {
                poses.push(scratch.score(i, ligand, reference_layout, |atoms, center, grid| {
                    serial.score_atoms(atoms, center, grid)
                })?);
                on_pose(poses.len(), total);
            }
        }
    }

    Ok(Scores {
        models: MODELS.map(str::to_owned),
        cases: vec![Case {
            case_id: case_id.to_owned(),
            poses,
        }],
    })
}

pub(crate) struct PoseScratch {
    grid: Vec<f32>,
    atoms: Vec<GridAtom>,
    receptor_len: usize,
}

impl PoseScratch {
    fn new(receptor: &[GridAtom]) -> Self {
        Self {
            grid: vec![0.0; TOTAL_VOXELS],
            atoms: receptor.to_vec(),
            receptor_len: receptor.len(),
        }
    }

    fn score(
        &mut self,
        index: usize,
        ligand: &kite3_sdf_typing::Ligand,
        reference_layout: bool,
        run: impl FnOnce(&[GridAtom], [f32; 3], &mut [f32]) -> anyhow::Result<([f32; 3], [f32; 3])>,
    ) -> Result<Pose, String> {
        let pose_id = format!("pose-{:04}", index + 1);
        let (scores, affinities_pk) = self.evaluate(ligand, reference_layout, run)
            .map_err(|e| format!("{pose_id}: {e}"))?;
        Ok(Pose { pose_id, scores, affinities_pk: Some(affinities_pk) })
    }

    pub(crate) fn evaluate(
        &mut self,
        ligand: &kite3_sdf_typing::Ligand,
        reference_layout: bool,
        run: impl FnOnce(&[GridAtom], [f32; 3], &mut [f32]) -> anyhow::Result<([f32; 3], [f32; 3])>,
    ) -> Result<([f32; 3], [f32; 3]), String> {
        self.atoms.truncate(self.receptor_len);
        let center = if reference_layout {
            let (ordered, center) = crate::score_layout::prepare(ligand)?;
            self.atoms.extend(ordered);
            center
        } else {
            let (ligand_atoms, center) = ligand.typed_atoms()?;
            self.atoms.extend(ligand_atoms.into_iter().map(|atom| GridAtom {
                xyz: atom.xyz,
                channel: atom.channel,
                radius: atom.radius,
            }));
            center
        };
        run(&self.atoms, center, &mut self.grid).map_err(|e| format!("{e:#}"))
    }
}

#[derive(Serialize)]
pub(crate) struct TypingReport {
    receptor: Vec<Atom>,
    poses: Vec<TypedLigand>,
}

#[derive(Serialize)]
struct Atom {
    xyz: [f32; 3],
    channel: usize,
    radius: f32,
}

#[derive(Serialize)]
struct TypedLigand {
    center: [f32; 3],
    atoms: Vec<Atom>,
}

pub(crate) fn typing_report(pdb: &str, sdf: &str) -> Result<TypingReport, String> {
    let receptor = receptor_atoms(pdb)?
        .into_iter()
        .map(|atom| Atom {
            xyz: atom.xyz,
            channel: atom.channel,
            radius: atom.radius,
        })
        .collect();
    let mut poses = Vec::new();
    for (i, ligand) in kite3_sdf_typing::parse_sdf(sdf)?.iter().enumerate() {
        let (atoms, center) = ligand
            .typed_atoms()
            .map_err(|e| format!("pose {}: {e}", i + 1))?;
        poses.push(TypedLigand {
            center,
            atoms: atoms
                .into_iter()
                .map(|atom| Atom {
                    xyz: atom.xyz,
                    channel: atom.channel,
                    radius: atom.radius,
                })
                .collect(),
        });
    }
    Ok(TypingReport { receptor, poses })
}
