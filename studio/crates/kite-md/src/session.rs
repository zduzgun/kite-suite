use std::path::Path;
use std::sync::{Arc, RwLock};

use kite_proto::{
    encode_trajectory_frame, MdAlignMode, MdAnalysisReport, MdAnalyzeRequest, MdSessionSummary,
};

use crate::analysis::{
    align_indices_for_mode, analyze_trajectory, compute_rg_subset, compute_rmsd_subset,
    kabsch_transform_in_place, unwrap_pbc_solute_coords,
};
use crate::error::MdError;
use crate::topology::MdTopology;
use crate::trajectory::{TrajectoryIndex, TrajectorySource};

/// Prepared single-frame coordinates & metrics aligned to reference.
#[derive(Debug, Clone)]
pub struct PreparedFrame {
    pub step: i32,
    pub time_ps: f32,
    pub aligned: bool,
    pub rmsd_angstrom: Option<f32>,
    pub rg_angstrom: Option<f32>,
    pub box_angstrom: Option<[f32; 9]>,
    pub coords_angstrom: Vec<f32>,
}

const MD_PREPARED_FRAME_CACHE_CAP: usize = 64;
const MD_SMOOTH_WINDOW_MAX: usize = 15;

fn md_align_key(mode: MdAlignMode) -> u8 {
    match mode {
        MdAlignMode::Ca => 0,
        MdAlignMode::Backbone => 1,
        MdAlignMode::None => 2,
    }
}

#[derive(Debug, Default)]
struct PreparedFrameCache {
    cap: usize,
    entries: std::collections::HashMap<(u8, usize), std::sync::Arc<PreparedFrame>>,
    order: std::collections::VecDeque<(u8, usize)>,
}

impl PreparedFrameCache {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            cap,
            entries: std::collections::HashMap::with_capacity(cap),
            order: std::collections::VecDeque::with_capacity(cap),
        }
    }

    fn get(&self, key: (u8, usize)) -> Option<std::sync::Arc<PreparedFrame>> {
        self.entries.get(&key).cloned()
    }

    fn insert(&mut self, key: (u8, usize), frame: std::sync::Arc<PreparedFrame>) {
        if let std::collections::hash_map::Entry::Occupied(mut existing) = self.entries.entry(key) {
            existing.insert(frame);
            return;
        }
        while self.entries.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.entries.insert(key, frame);
    }
}

/// Streaming MD session holding parsed topology, O(1) trajectory byte index, and latest analytics cache.
#[derive(Debug)]
pub struct MdSession {
    pub session_id: String,
    pub topology: MdTopology,
    pub trajectory: TrajectoryIndex,
    pub ref_solute_coords: Vec<f32>,
    pub strip_solvent: bool,
    pub ligand_res_override: Option<String>,
    last_report: RwLock<Option<MdAnalysisReport>>,
    frame_cache: RwLock<PreparedFrameCache>,
}

impl MdSession {
    /// Opens a topology + trajectory file pair directly from disk for constant-memory streaming.
    pub fn open_files(
        session_id: String,
        topology_path: &Path,
        trajectory_path: Option<&Path>,
        strip_solvent: bool,
        ligand_res: Option<&str>,
    ) -> Result<Self, MdError> {
        let traj_target = trajectory_path.unwrap_or(topology_path);
        let topology = MdTopology::from_file(topology_path, strip_solvent, ligand_res)?;
        let trajectory = TrajectoryIndex::open_path(traj_target)?;
        Self::finish_open(
            session_id,
            topology,
            trajectory,
            strip_solvent,
            ligand_res.map(str::to_string),
        )
    }

    /// Opens a streaming disk-backed trajectory using in-memory topology text (zero temporary files).
    pub fn open_with_disk_trajectory(
        session_id: String,
        topology_filename: &str,
        topology_text: &str,
        trajectory_path: &Path,
        strip_solvent: bool,
        ligand_res: Option<&str>,
    ) -> Result<Self, MdError> {
        let topology =
            MdTopology::from_text(topology_filename, topology_text, strip_solvent, ligand_res)?;
        let trajectory = TrajectoryIndex::open_path(trajectory_path)?;
        Self::finish_open(
            session_id,
            topology,
            trajectory,
            strip_solvent,
            ligand_res.map(str::to_string),
        )
    }

    /// Opens an in-memory MD session from uploaded topology text and raw trajectory bytes.
    pub fn open_memory(
        session_id: String,
        topology_filename: &str,
        topology_text: &str,
        trajectory_filename: Option<&str>,
        trajectory_bytes: Option<Vec<u8>>,
        strip_solvent: bool,
        ligand_res: Option<&str>,
    ) -> Result<Self, MdError> {
        let topology =
            MdTopology::from_text(topology_filename, topology_text, strip_solvent, ligand_res)?;
        let traj = match (trajectory_filename, trajectory_bytes) {
            (Some(name), Some(bytes)) if !bytes.is_empty() => {
                TrajectoryIndex::open_memory(name, Arc::new(bytes))?
            }
            _ => TrajectoryIndex::open_memory(
                topology_filename,
                Arc::new(topology_text.as_bytes().to_vec()),
            )?,
        };
        Self::finish_open(
            session_id,
            topology,
            traj,
            strip_solvent,
            ligand_res.map(str::to_string),
        )
    }

    /// Opens a detached MD session backed by topology reference coordinates and optional cached analytics.
    #[allow(clippy::too_many_arguments)]
    pub fn open_detached(
        session_id: String,
        topology_filename: &str,
        topology_text: &str,
        strip_solvent: bool,
        ligand_res: Option<&str>,
        traj_label: String,
        expected_sha256: String,
        expected_bytes: u64,
        traj_format: kite_proto::MdFormat,
        frame_count: usize,
        has_box: bool,
        time_range: (f32, f32, f32),
        cached_report: Option<MdAnalysisReport>,
    ) -> Result<Self, MdError> {
        let topology =
            MdTopology::from_text(topology_filename, topology_text, strip_solvent, ligand_res)?;
        let mut ref_frame_coords = vec![0.0f32; topology.total_atoms * 3];
        for (s_idx, atom) in topology.solute_atoms.iter().enumerate() {
            if let Some(&raw_idx) = topology.solute_to_raw.get(s_idx) {
                let off = raw_idx * 3;
                if off + 2 < ref_frame_coords.len() {
                    ref_frame_coords[off..off + 3].copy_from_slice(&atom.ref_xyz);
                }
            }
        }
        let traj = TrajectoryIndex::open_detached(
            traj_label,
            expected_sha256,
            expected_bytes,
            traj_format,
            topology.total_atoms,
            frame_count.max(1),
            has_box,
            time_range,
            ref_frame_coords,
            topology.raw_box_angstrom,
        );
        let session = Self::finish_open(
            session_id,
            topology,
            traj,
            strip_solvent,
            ligand_res.map(str::to_string),
        )?;
        session.set_last_report(cached_report);
        Ok(session)
    }

    fn finish_open(
        session_id: String,
        topology: MdTopology,
        trajectory: TrajectoryIndex,
        strip_solvent: bool,
        ligand_res_override: Option<String>,
    ) -> Result<Self, MdError> {
        if trajectory.natoms != topology.total_atoms {
            return Err(MdError::InvalidInput(format!(
                "atom count mismatch between topology ({}) and trajectory ({})",
                topology.total_atoms, trajectory.natoms
            )));
        }
        let raw0 = trajectory.read_raw_frame(0)?;
        let mut ref_solute_coords = topology.slice_solute_coords(&raw0.coords_angstrom)?;
        unwrap_pbc_solute_coords(&topology, &mut ref_solute_coords, raw0.box_angstrom);

        Ok(Self {
            session_id,
            topology,
            trajectory,
            ref_solute_coords,
            strip_solvent,
            ligand_res_override,
            last_report: RwLock::new(None),
            frame_cache: RwLock::new(PreparedFrameCache::new(MD_PREPARED_FRAME_CACHE_CAP)),
        })
    }

    /// Returns lightweight UI metadata describing the opened MD session.
    pub fn summary(&self) -> MdSessionSummary {
        let (start_time_ps, end_time_ps, dt_ps) = self.trajectory.time_range();
        MdSessionSummary {
            session_id: self.session_id.clone(),
            title: self.topology.title.clone(),
            topology_format: self.topology.format,
            trajectory_format: self.trajectory.format,
            total_atoms: self.topology.total_atoms,
            solute_atoms: self.topology.solute_atoms.len(),
            protein_atoms: self.topology.protein_indices.len(),
            ligand_atoms: self.topology.ligand_indices.len(),
            metal_atoms: self.topology.metal_indices.len(),
            solvent_stripped: self.topology.solvent_stripped,
            frame_count: self.trajectory.frame_count,
            start_time_ps,
            end_time_ps,
            dt_ps,
            has_box: self.trajectory.has_box || self.topology.raw_box_angstrom.is_some(),
            chain_ids: self.topology.chain_ids.clone(),
            ligand_res: self.topology.ligand_res.clone(),
            metal_labels: self.topology.metal_labels.clone(),
        }
    }

    /// Emits canonical solute PDB records matching streamed coordinate indices `0..solute_atoms`.
    pub fn topology_pdb(&self) -> Result<String, MdError> {
        self.topology.emit_solute_pdb(&self.ref_solute_coords)
    }

    /// Reads, unwraps, optionally Kabsch-aligns one trajectory frame, and computes live RMSD/Rg.
    pub fn read_prepared_frame(
        &self,
        frame_index: usize,
        align_mode: MdAlignMode,
    ) -> Result<PreparedFrame, MdError> {
        let raw = self.trajectory.read_raw_frame(frame_index)?;
        let mut solute = self.topology.slice_solute_coords(&raw.coords_angstrom)?;
        unwrap_pbc_solute_coords(&self.topology, &mut solute, raw.box_angstrom);

        let fit_idx = align_indices_for_mode(&self.topology, align_mode);
        let aligned = if !fit_idx.is_empty() {
            kabsch_transform_in_place(&self.ref_solute_coords, &mut solute, fit_idx)
        } else {
            false
        };

        let bb_idx = if !self.topology.backbone_indices.is_empty() {
            &self.topology.backbone_indices
        } else if !self.topology.ca_indices.is_empty() {
            &self.topology.ca_indices
        } else {
            &self.topology.protein_indices
        };
        let rmsd_angstrom = compute_rmsd_subset(&self.ref_solute_coords, &solute, bb_idx);
        let rg_angstrom = if !self.topology.protein_indices.is_empty() {
            Some(compute_rg_subset(&solute, &self.topology.protein_indices))
        } else {
            None
        };

        Ok(PreparedFrame {
            step: raw.step,
            time_ps: raw.time_ps,
            aligned,
            rmsd_angstrom,
            rg_angstrom,
            box_angstrom: raw.box_angstrom,
            coords_angstrom: solute,
        })
    }

    /// Reads and frames one trajectory snapshot as a binary [`kite_proto::FrameKind::TrajectoryFrame`].
    /// Reads an aligned single frame using the bounded in-memory LRU/FIFO cache.
    pub fn read_prepared_frame_cached(
        &self,
        frame_index: usize,
        align_mode: MdAlignMode,
    ) -> Result<std::sync::Arc<PreparedFrame>, MdError> {
        let key = (md_align_key(align_mode), frame_index);
        if let Ok(guard) = self.frame_cache.read() {
            if let Some(hit) = guard.get(key) {
                return Ok(hit);
            }
        }
        let prepared = std::sync::Arc::new(self.read_prepared_frame(frame_index, align_mode)?);
        if let Ok(mut guard) = self.frame_cache.write() {
            guard.insert(key, std::sync::Arc::clone(&prepared));
        }
        Ok(prepared)
    }

    /// Reads an aligned frame optionally averaged across a symmetric VMD-style window `[i - w ..= i + w]`.
    pub fn read_smoothed_frame(
        &self,
        frame_index: usize,
        align_mode: MdAlignMode,
        smooth_window: usize,
    ) -> Result<std::sync::Arc<PreparedFrame>, MdError> {
        let total = self.trajectory.frame_count;
        if frame_index >= total {
            return Err(MdError::InvalidInput(format!(
                "frame_index {frame_index} out of bounds (frame_count={total})"
            )));
        }
        let w = smooth_window.min(MD_SMOOTH_WINDOW_MAX);
        let center = self.read_prepared_frame_cached(frame_index, align_mode)?;
        if w == 0 || total <= 1 {
            return Ok(center);
        }

        let lo = frame_index.saturating_sub(w);
        let hi = (frame_index + w).min(total - 1);
        let coord_len = center.coords_angstrom.len();
        let mut accum = vec![0.0f64; coord_len];
        let mut count = 0usize;
        for idx in lo..=hi {
            let f = if idx == frame_index {
                std::sync::Arc::clone(&center)
            } else {
                self.read_prepared_frame_cached(idx, align_mode)?
            };
            if f.coords_angstrom.len() == coord_len {
                for (acc, &val) in accum.iter_mut().zip(f.coords_angstrom.iter()) {
                    *acc += f64::from(val);
                }
                count += 1;
            }
        }

        let inv = if count > 0 { 1.0 / (count as f64) } else { 1.0 };
        Ok(std::sync::Arc::new(PreparedFrame {
            step: center.step,
            time_ps: center.time_ps,
            aligned: center.aligned,
            rmsd_angstrom: center.rmsd_angstrom,
            rg_angstrom: center.rg_angstrom,
            box_angstrom: center.box_angstrom,
            coords_angstrom: accum.into_iter().map(|v| (v * inv) as f32).collect(),
        }))
    }

    /// Encodes a smoothed (or raw if `smooth_window == 0`) MD frame into a binary `TrajectoryFrame` packet.
    pub fn read_frame_packet_smoothed(
        &self,
        frame_index: usize,
        align_mode: MdAlignMode,
        smooth_window: usize,
        request_id: u64,
    ) -> Result<Vec<u8>, MdError> {
        let f = self.read_smoothed_frame(frame_index, align_mode, smooth_window)?;
        Ok(encode_trajectory_frame(
            request_id,
            frame_index as u32,
            self.trajectory.frame_count as u32,
            f.step,
            f.time_ps,
            f.aligned,
            f.rmsd_angstrom,
            f.rg_angstrom,
            f.box_angstrom,
            &f.coords_angstrom,
        )?)
    }

    pub fn read_frame_packet(
        &self,
        frame_index: usize,
        align_mode: MdAlignMode,
        request_id: u64,
    ) -> Result<Vec<u8>, MdError> {
        let f = self.read_prepared_frame_cached(frame_index, align_mode)?;
        encode_trajectory_frame(
            request_id,
            frame_index as u32,
            self.trajectory.frame_count as u32,
            f.step,
            f.time_ps,
            f.aligned,
            f.rmsd_angstrom,
            f.rg_angstrom,
            f.box_angstrom,
            &f.coords_angstrom,
        )
        .map_err(MdError::from)
    }

    /// Emits a full canonical PDB snapshot of `frame_index` for Studio Render or docking handoff.
    pub fn snapshot_pdb(
        &self,
        frame_index: usize,
        align_mode: MdAlignMode,
    ) -> Result<String, MdError> {
        let f = self.read_prepared_frame(frame_index, align_mode)?;
        self.topology.emit_solute_pdb(&f.coords_angstrom)
    }

    /// Runs streaming RMSD/RMSF/Rg/SASA/H-bond/metal analytics and caches the latest report.
    pub fn analyze(&self, req: &MdAnalyzeRequest) -> Result<MdAnalysisReport, MdError> {
        if self.trajectory.is_detached() {
            return self.last_report().ok_or_else(|| {
                MdError::InvalidInput(
                    "External trajectory file is detached and no cached analysis report is available."
                        .to_string(),
                )
            });
        }
        let report = analyze_trajectory(&self.session_id, &self.topology, &self.trajectory, req)?;
        if let Ok(mut guard) = self.last_report.write() {
            *guard = Some(report.clone());
        }
        Ok(report)
    }

    /// Replaces the cached MD analysis report on this session (e.g. when restoring `.kiteproj`).
    pub fn set_last_report(&self, report: Option<MdAnalysisReport>) {
        if let Ok(mut guard) = self.last_report.write() {
            *guard = report;
        }
    }

    /// Returns the most recently computed analysis report for this session, if available.
    pub fn last_report(&self) -> Option<MdAnalysisReport> {
        self.last_report.read().ok().and_then(|g| g.clone())
    }

    pub fn source_label(&self) -> String {
        match &self.trajectory.source {
            TrajectorySource::Disk(p) => p.display().to_string(),
            TrajectorySource::Memory { label, .. }
            | TrajectorySource::DetachedExternal { label, .. } => label.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_proto::MdFormat;

    #[test]
    fn detached_session_preserves_topology_frame0_and_cached_report() {
        let pdb = "\
ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C
ATOM      2  N   ALA A   1       0.000   2.000   3.000  1.00  0.00           N
HETATM    3  O   HOH W   1      10.000  10.000  10.000  1.00  0.00           O
END
";
        let cached = MdAnalysisReport {
            session_id: "md_det_1".to_string(),
            align_mode: MdAlignMode::Ca,
            reference_frame: 0,
            analyzed_frames: 5,
            total_frames: 100,
            stride: 20,
            mean_backbone_rmsd_angstrom: 1.15,
            max_backbone_rmsd_angstrom: 1.45,
            mean_ligand_rmsd_angstrom: None,
            max_ligand_rmsd_angstrom: None,
            mean_rg_angstrom: 12.3,
            mean_sasa_angstrom2: None,
            mean_buried_sasa_angstrom2: None,
            compute_ms: 42,
            frames: Vec::new(),
            rmsf: Vec::new(),
            hbonds: Vec::new(),
            metals: Vec::new(),
        };

        let sess = MdSession::open_detached(
            "md_det_1".to_string(),
            "top.pdb",
            pdb,
            true,
            None,
            "missing.xtc".to_string(),
            "abc123".to_string(),
            9_000_000_000,
            MdFormat::Xtc,
            100,
            false,
            (0.0, 990.0, 10.0),
            Some(cached.clone()),
        )
        .expect("open_detached");

        assert!(sess.trajectory.is_detached());
        assert_eq!(sess.topology.source_filename, "top.pdb");
        assert!(sess.topology.raw_text.contains("ATOM      1  CA  ALA"));
        assert!(sess.trajectory.read_raw_frame(0).is_ok());
        assert!(sess.trajectory.read_raw_frame(1).is_err());

        let report = sess
            .analyze(&MdAnalyzeRequest {
                session_id: "md_det_1".to_string(),
                ..Default::default()
            })
            .expect("returns cached report");
        assert_eq!(report, cached);
    }
}
