use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kite_proto::MdFormat;

use crate::dcd::{index_dcd, read_dcd_frame, DcdIndex};
use crate::error::MdError;
use crate::pdb_traj::{index_pdb_trajectory, read_pdb_trajectory_frame, PdbTrajectoryIndex};
use crate::xtc::{index_xtc, read_xtc_frame, XtcIndex};

/// Origin of trajectory bytes: streamed directly from disk (`File`), uploaded into memory,
/// or a detached external trajectory file reference (`ExternalFileRef`) from a `.kiteproj` bundle.
#[derive(Debug, Clone)]
pub enum TrajectorySource {
    Disk(PathBuf),
    Memory {
        label: String,
        bytes: Arc<Vec<u8>>,
    },
    DetachedExternal {
        label: String,
        expected_sha256: String,
        expected_bytes: u64,
    },
}

impl TrajectorySource {
    pub fn label(&self) -> String {
        match self {
            Self::Disk(p) => p.display().to_string(),
            Self::Memory { label, .. } | Self::DetachedExternal { label, .. } => label.clone(),
        }
    }
}

struct ArcBytes(Arc<Vec<u8>>);

impl AsRef<[u8]> for ArcBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

fn open_source_reader(source: &TrajectorySource) -> Result<Box<dyn ReadSeek>, MdError> {
    match source {
        TrajectorySource::Disk(path) => {
            let file = File::open(path).map_err(|source| MdError::Io {
                path: path.display().to_string(),
                source,
            })?;
            Ok(Box::new(BufReader::new(file)))
        }
        TrajectorySource::Memory { bytes, .. } => Ok(Box::new(Cursor::new(ArcBytes(bytes.clone())))),
        TrajectorySource::DetachedExternal {
            label,
            expected_sha256,
            ..
        } => Err(MdError::InvalidInput(format!(
            "external trajectory {label:?} (sha256={expected_sha256}) is detached; reattach the file to stream frames"
        ))),
    }
}

#[derive(Debug, Clone)]
pub struct RawTrajectoryFrame {
    pub frame_index: usize,
    pub step: i32,
    pub time_ps: f32,
    pub box_angstrom: Option<[f32; 9]>,
    pub coords_angstrom: Vec<f32>,
}

#[derive(Debug, Clone)]
pub enum TrajectoryFormatIndex {
    Xtc(XtcIndex),
    Dcd(DcdIndex),
    PdbModels(PdbTrajectoryIndex),
    Detached {
        start_time_ps: f32,
        end_time_ps: f32,
        dt_ps: f32,
        ref_frame_coords: Vec<f32>,
        ref_box: Option<[f32; 9]>,
    },
}

#[derive(Debug, Clone)]
pub struct TrajectoryIndex {
    pub source: TrajectorySource,
    pub format: MdFormat,
    pub natoms: usize,
    pub frame_count: usize,
    pub has_box: bool,
    pub inner: TrajectoryFormatIndex,
    disk_reader: std::sync::Arc<std::sync::Mutex<Option<std::io::BufReader<std::fs::File>>>>,
}

impl TrajectoryIndex {
    pub fn open_path(path: &Path) -> Result<Self, MdError> {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("trajectory");
        Self::open_source(name, TrajectorySource::Disk(path.to_path_buf()))
    }

    pub fn open_memory(label: &str, bytes: Arc<Vec<u8>>) -> Result<Self, MdError> {
        Self::open_source(
            label,
            TrajectorySource::Memory {
                label: label.to_string(),
                bytes,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_detached(
        label: String,
        expected_sha256: String,
        expected_bytes: u64,
        format: MdFormat,
        natoms: usize,
        frame_count: usize,
        has_box: bool,
        time_range: (f32, f32, f32),
        ref_frame_coords: Vec<f32>,
        ref_box: Option<[f32; 9]>,
    ) -> Self {
        Self {
            source: TrajectorySource::DetachedExternal {
                label,
                expected_sha256,
                expected_bytes,
            },
            format,
            natoms,
            frame_count: frame_count.max(1),
            has_box,
            inner: TrajectoryFormatIndex::Detached {
                start_time_ps: time_range.0,
                end_time_ps: time_range.1,
                dt_ps: time_range.2,
                ref_frame_coords,
                ref_box,
            },
            disk_reader: std::sync::Arc::new(std::sync::Mutex::new(None)),
        }
    }

    pub fn is_detached(&self) -> bool {
        matches!(self.source, TrajectorySource::DetachedExternal { .. })
            || matches!(self.inner, TrajectoryFormatIndex::Detached { .. })
    }

    fn open_source(filename_hint: &str, source: TrajectorySource) -> Result<Self, MdError> {
        let lower = filename_hint.trim().to_ascii_lowercase();
        let label = source.label();
        let mut reader = open_source_reader(&source)?;

        let format = if lower.ends_with(".xtc") {
            MdFormat::Xtc
        } else if lower.ends_with(".dcd") {
            MdFormat::Dcd
        } else if lower.ends_with(".pdb") || lower.ends_with(".ent") {
            MdFormat::Pdb
        } else {
            let mut magic = [0u8; 8];
            let n = reader.read(&mut magic).map_err(|err| MdError::Io {
                path: label.clone(),
                source: err,
            })?;
            reader
                .seek(std::io::SeekFrom::Start(0))
                .map_err(|err| MdError::Io {
                    path: label.clone(),
                    source: err,
                })?;
            if n >= 4
                && matches!(
                    i32::from_be_bytes(magic[0..4].try_into().unwrap()),
                    1995 | 2023
                )
            {
                MdFormat::Xtc
            } else if n >= 8 && &magic[4..8] == b"CORD" {
                MdFormat::Dcd
            } else {
                return Err(MdError::InvalidInput(format!(
                    "unsupported trajectory format for {filename_hint:?}; supported: .xtc, .dcd, .pdb"
                )));
            }
        };

        match format {
            MdFormat::Xtc => {
                let idx = index_xtc(&mut reader, &label)?;
                let has_box = idx
                    .frames
                    .first()
                    .is_some_and(|f| f.box_angstrom.iter().any(|v| v.abs() > 0.1));
                Ok(Self {
                    source,
                    format,
                    natoms: idx.natoms,
                    frame_count: idx.frames.len(),
                    has_box,
                    inner: TrajectoryFormatIndex::Xtc(idx),
                    disk_reader: std::sync::Arc::new(std::sync::Mutex::new(None)),
                })
            }
            MdFormat::Dcd => {
                let idx = index_dcd(&mut reader, &label)?;
                Ok(Self {
                    source,
                    format,
                    natoms: idx.natoms,
                    frame_count: idx.nframes,
                    has_box: idx.has_extra_block,
                    inner: TrajectoryFormatIndex::Dcd(idx),
                    disk_reader: std::sync::Arc::new(std::sync::Mutex::new(None)),
                })
            }
            MdFormat::Pdb => {
                let idx = index_pdb_trajectory(&mut reader, &label)?;
                Ok(Self {
                    source,
                    format,
                    natoms: idx.natoms,
                    frame_count: idx.frames.len(),
                    has_box: false,
                    inner: TrajectoryFormatIndex::PdbModels(idx),
                    disk_reader: std::sync::Arc::new(std::sync::Mutex::new(None)),
                })
            }
            MdFormat::Gro => Err(MdError::InvalidInput(
                "GRO is supported as topology; pass .xtc, .dcd, or multi-MODEL .pdb for trajectories"
                    .to_string(),
            )),
        }
    }

    pub fn frame_step_and_time(&self, frame_index: usize) -> Option<(i32, f32)> {
        match &self.inner {
            TrajectoryFormatIndex::Xtc(idx) => {
                idx.frames.get(frame_index).map(|f| (f.step, f.time_ps))
            }
            TrajectoryFormatIndex::Dcd(idx) => {
                if frame_index < idx.nframes {
                    let step = idx.istart + (frame_index as i32) * idx.nsavc;
                    let time_ps = (frame_index as f64 * idx.delta * f64::from(idx.nsavc)) as f32;
                    Some((step, time_ps))
                } else {
                    None
                }
            }
            TrajectoryFormatIndex::PdbModels(idx) => {
                idx.frames.get(frame_index).map(|f| (f.step, f.time_ps))
            }
            TrajectoryFormatIndex::Detached {
                start_time_ps,
                dt_ps,
                ..
            } => {
                if frame_index < self.frame_count {
                    Some((frame_index as i32, *start_time_ps + (frame_index as f32) * *dt_ps))
                } else {
                    None
                }
            }
        }
    }

    pub fn time_range(&self) -> (f32, f32, f32) {
        if let TrajectoryFormatIndex::Detached {
            start_time_ps,
            end_time_ps,
            dt_ps,
            ..
        } = &self.inner
        {
            return (*start_time_ps, *end_time_ps, *dt_ps);
        }
        let start = self
            .frame_step_and_time(0)
            .map(|(_, t)| t)
            .unwrap_or(0.0);
        let end = self
            .frame_step_and_time(self.frame_count.saturating_sub(1))
            .map(|(_, t)| t)
            .unwrap_or(start);
        let dt = if self.frame_count > 1 {
            let t1 = self.frame_step_and_time(1).map(|(_, t)| t).unwrap_or(start);
            (t1 - start).max(0.0)
        } else {
            0.0
        };
        (start, end, dt)
    }

    /// Reads one raw frame (in Ångströms) cleanly using O(1) disk seeking.
    /// Reuses a persistent buffered file handle for disk trajectories so playback
    /// avoids repeated OS open/close calls.
    pub fn read_raw_frame(&self, frame_index: usize) -> Result<RawTrajectoryFrame, MdError> {
        if frame_index >= self.frame_count {
            return Err(MdError::InvalidInput(format!(
                "frame_index {frame_index} out of bounds (frame_count={})",
                self.frame_count
            )));
        }
        if let TrajectoryFormatIndex::Detached {
            start_time_ps,
            ref_frame_coords,
            ref_box,
            ..
        } = &self.inner
        {
            if frame_index == 0 {
                return Ok(RawTrajectoryFrame {
                    frame_index: 0,
                    step: 0,
                    time_ps: *start_time_ps,
                    box_angstrom: *ref_box,
                    coords_angstrom: ref_frame_coords.clone(),
                });
            }
            let (label, sha) = match &self.source {
                TrajectorySource::DetachedExternal {
                    label,
                    expected_sha256,
                    ..
                } => (label.as_str(), expected_sha256.as_str()),
                _ => ("trajectory", ""),
            };
            return Err(MdError::InvalidInput(format!(
                "external trajectory '{label}' (sha256={sha}) is detached; only reference frame 0 and cached analysis are available"
            )));
        }
        if let TrajectorySource::Disk(path) = &self.source {
            let mut guard = self.disk_reader.lock().map_err(|_| {
                MdError::InvalidInput("trajectory disk reader lock poisoned".to_string())
            })?;
            if guard.is_none() {
                let file = std::fs::File::open(path).map_err(|source| MdError::Io {
                    path: path.display().to_string(),
                    source,
                })?;
                *guard = Some(std::io::BufReader::with_capacity(256 * 1024, file));
            }
            if let Some(reader) = guard.as_mut() {
                return self.read_frame_with_reader(reader, frame_index);
            }
        }
        let mut reader = open_source_reader(&self.source)?;
        self.read_frame_with_reader(&mut reader, frame_index)
    }

    /// Streams raw frames across `[frame_indices]` using a single persistent `BufReader<File>` handle!
    pub fn stream_frames<F>(
        &self,
        frame_indices: &[usize],
        mut on_frame: F,
    ) -> Result<(), MdError>
    where
        F: FnMut(RawTrajectoryFrame) -> Result<(), MdError>,
    {
        let mut reader = open_source_reader(&self.source)?;
        for &idx in frame_indices {
            if idx >= self.frame_count {
                return Err(MdError::InvalidInput(format!(
                    "frame_index {idx} out of bounds (frame_count={})",
                    self.frame_count
                )));
            }
            let frame = self.read_frame_with_reader(&mut reader, idx)?;
            on_frame(frame)?;
        }
        Ok(())
    }

    fn read_frame_with_reader<R: std::io::Read + std::io::Seek>(
        &self,
        reader: &mut R,
        frame_index: usize,
    ) -> Result<RawTrajectoryFrame, MdError> {
        let label = self.source.label();
        match &self.inner {
            TrajectoryFormatIndex::Xtc(idx) => {
                let meta = &idx.frames[frame_index];
                let coords = read_xtc_frame(reader, meta, &label)?;
                let has_box = meta.box_angstrom.iter().any(|v| v.abs() > 0.1);
                Ok(RawTrajectoryFrame {
                    frame_index,
                    step: meta.step,
                    time_ps: meta.time_ps,
                    box_angstrom: has_box.then_some(meta.box_angstrom),
                    coords_angstrom: coords,
                })
            }
            TrajectoryFormatIndex::Dcd(idx) => {
                let (coords, box_ang) = read_dcd_frame(reader, idx, frame_index, &label)?;
                let (step, time_ps) = self
                    .frame_step_and_time(frame_index)
                    .unwrap_or((frame_index as i32, frame_index as f32));
                Ok(RawTrajectoryFrame {
                    frame_index,
                    step,
                    time_ps,
                    box_angstrom: box_ang,
                    coords_angstrom: coords,
                })
            }
            TrajectoryFormatIndex::PdbModels(idx) => {
                let meta = &idx.frames[frame_index];
                let coords = read_pdb_trajectory_frame(reader, meta, idx.natoms, &label)?;
                Ok(RawTrajectoryFrame {
                    frame_index,
                    step: meta.step,
                    time_ps: meta.time_ps,
                    box_angstrom: None,
                    coords_angstrom: coords,
                })
            }
            TrajectoryFormatIndex::Detached { .. } => Err(MdError::InvalidInput(format!(
                "external trajectory '{}' is detached",
                self.source.label()
            ))),
        }
    }
}
