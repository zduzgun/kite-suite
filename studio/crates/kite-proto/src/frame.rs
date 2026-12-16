use serde::{Deserialize, Serialize};

use crate::analysis::SurfaceSasaMetrics;
use crate::error::ProtoError;

/// Fixed binary frame header size in bytes.
pub const HEADER_SIZE: usize = 32;

/// Four-byte frame magic identifier (`KITE`).
pub const MAGIC: [u8; 4] = *b"KITE";

/// Current binary frame protocol version.
pub const PROTOCOL_VERSION: u16 = 1;

/// Byte size of the binary `MeshChunk` sub-header inside a [`FrameKind::MeshChunk`] payload.
pub const MESH_CHUNK_HEADER_BYTES: usize = 16;

/// Sub-header flag indicating per-vertex normalized SASA exposure `f32[vertex_count]` is included.
pub const MESH_FLAG_HAS_VERTEX_SASA: u32 = 1;

/// Byte size of the binary `TrajectoryFrame` sub-header inside [`FrameKind::TrajectoryFrame`].
pub const TRAJECTORY_FRAME_HEADER_BYTES: usize = 32;

/// Sub-header flag indicating a 9-float Cartesian simulation box matrix `[3x3]` (Å) precedes atom coordinates.
pub const TRAJECTORY_FLAG_HAS_BOX: u32 = 1;

/// Sub-header flag indicating coordinates were Kabsch-aligned to the session reference frame.
pub const TRAJECTORY_FLAG_ALIGNED_TO_REF: u32 = 2;

/// Discriminant identifying the payload format carried by a `KITE` binary frame.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameKind {
    TopologyBytes = 1,
    PoseFrame = 2,
    MeshChunk = 3,
    BenchBlob = 4,
    TrajectoryFrame = 5,
}

impl TryFrom<u16> for FrameKind {
    type Error = ProtoError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::TopologyBytes),
            2 => Ok(Self::PoseFrame),
            3 => Ok(Self::MeshChunk),
            4 => Ok(Self::BenchBlob),
            5 => Ok(Self::TrajectoryFrame),
            other => Err(ProtoError::UnknownFrameKind(other)),
        }
    }
}

/// Decoded 32-byte little-endian binary frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: u16,
    pub kind: FrameKind,
    pub flags: u32,
    pub request_id: u64,
    pub payload_len: u32,
    pub element_count: u32,
    pub checksum: u32,
}

/// Docking / trajectory pose coordinates and affinity metadata carried inside a [`FrameKind::PoseFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PosePayload {
    pub run_id: u32,
    pub pose_id: u32,
    pub score_kcal: f32,
    pub coords: Vec<f32>,
}

/// Decoded molecular surface mesh and SASA metrics extracted from a [`FrameKind::MeshChunk`] frame.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedMeshChunk {
    pub header: FrameHeader,
    pub metrics: SurfaceSasaMetrics,
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub vertex_sasa: Vec<f32>,
    pub indices: Vec<u32>,
}

/// Decoded binary MD trajectory frame extracted from a [`FrameKind::TrajectoryFrame`] packet.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedTrajectoryFrame {
    pub header: FrameHeader,
    pub frame_index: u32,
    pub total_frames: u32,
    pub step: i32,
    pub time_ps: f32,
    pub atom_count: u32,
    pub flags: u32,
    pub rmsd_angstrom: Option<f32>,
    pub rg_angstrom: Option<f32>,
    pub box_angstrom: Option<[f32; 9]>,
    pub coords: Vec<f32>,
}

/// Computes the 32-bit FNV-1a checksum of `data`.
#[inline]
pub fn fnv1a32(data: &[u8]) -> u32 {
    const FNV_OFFSET_BASIS: u32 = 0x811c_9dc5;
    const FNV_PRIME: u32 = 0x0100_0193;

    let mut hash = FNV_OFFSET_BASIS;
    for &byte in data {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Encodes `payload` into a 32-byte little-endian `KITE` binary frame with FNV-1a checksum.
pub fn encode_frame(
    kind: FrameKind,
    request_id: u64,
    element_count: u32,
    payload: &[u8],
) -> Vec<u8> {
    let payload_len =
        u32::try_from(payload.len()).expect("frame payload length exceeds u32::MAX bytes");
    let checksum = fnv1a32(payload);

    let mut buf = Vec::with_capacity(HEADER_SIZE + payload.len());
    buf.extend_from_slice(&MAGIC);
    buf.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    buf.extend_from_slice(&(kind as u16).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&request_id.to_le_bytes());
    buf.extend_from_slice(&payload_len.to_le_bytes());
    buf.extend_from_slice(&element_count.to_le_bytes());
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf.extend_from_slice(payload);
    buf
}

/// Decodes and validates a 32-byte little-endian `KITE` binary frame, returning header and payload slice.
pub fn decode_frame(bytes: &[u8]) -> Result<(FrameHeader, &[u8]), ProtoError> {
    if bytes.len() < HEADER_SIZE {
        return Err(ProtoError::FrameTooShort(bytes.len()));
    }

    let magic: [u8; 4] = bytes[0..4].try_into().expect("slice length is 4");
    if magic != MAGIC {
        return Err(ProtoError::InvalidMagic(magic));
    }

    let version = u16::from_le_bytes(bytes[4..6].try_into().expect("slice length is 2"));
    if version != PROTOCOL_VERSION {
        return Err(ProtoError::UnsupportedVersion(version));
    }

    let kind_raw = u16::from_le_bytes(bytes[6..8].try_into().expect("slice length is 2"));
    let kind = FrameKind::try_from(kind_raw)?;

    let flags = u32::from_le_bytes(bytes[8..12].try_into().expect("slice length is 4"));
    let request_id = u64::from_le_bytes(bytes[12..20].try_into().expect("slice length is 8"));
    let payload_len = u32::from_le_bytes(bytes[20..24].try_into().expect("slice length is 4"));
    let element_count = u32::from_le_bytes(bytes[24..28].try_into().expect("slice length is 4"));
    let checksum = u32::from_le_bytes(bytes[28..32].try_into().expect("slice length is 4"));

    let payload_len_usize =
        usize::try_from(payload_len).map_err(|_| ProtoError::PayloadLengthOverflow(payload_len))?;
    let expected_total = HEADER_SIZE
        .checked_add(payload_len_usize)
        .ok_or(ProtoError::PayloadLengthOverflow(payload_len))?;

    if bytes.len() != expected_total {
        return Err(ProtoError::PayloadLengthMismatch {
            expected: expected_total,
            actual: bytes.len(),
        });
    }

    let payload = &bytes[HEADER_SIZE..];
    if checksum != 0 {
        let actual_checksum = fnv1a32(payload);
        if actual_checksum != checksum {
            return Err(ProtoError::ChecksumMismatch {
                expected: checksum,
                actual: actual_checksum,
            });
        }
    }

    let header = FrameHeader {
        version,
        kind,
        flags,
        request_id,
        payload_len,
        element_count,
        checksum,
    };

    Ok((header, payload))
}

/// Encodes a [`PosePayload`] into a complete [`FrameKind::PoseFrame`] binary frame.
pub fn encode_pose_frame(request_id: u64, pose: &PosePayload) -> Vec<u8> {
    assert_eq!(
        pose.coords.len() % 3,
        0,
        "PosePayload coords length ({}) must be a multiple of 3",
        pose.coords.len()
    );
    let atom_count =
        u32::try_from(pose.coords.len() / 3).expect("PosePayload atom count exceeds u32::MAX");

    let mut payload = Vec::with_capacity(16 + pose.coords.len() * 4);
    payload.extend_from_slice(&pose.run_id.to_le_bytes());
    payload.extend_from_slice(&pose.pose_id.to_le_bytes());
    payload.extend_from_slice(&pose.score_kcal.to_le_bytes());
    payload.extend_from_slice(&atom_count.to_le_bytes());
    for &coord in &pose.coords {
        payload.extend_from_slice(&coord.to_le_bytes());
    }

    encode_frame(FrameKind::PoseFrame, request_id, atom_count, &payload)
}

/// Decodes a [`PosePayload`] from a [`FrameKind::PoseFrame`] payload slice.
pub fn decode_pose_payload(payload: &[u8]) -> Result<PosePayload, ProtoError> {
    const POSE_HEADER_SIZE: usize = 16;

    if payload.len() < POSE_HEADER_SIZE {
        return Err(ProtoError::InvalidPosePayload(format!(
            "expected at least {POSE_HEADER_SIZE} bytes, got {}",
            payload.len()
        )));
    }

    let run_id = u32::from_le_bytes(payload[0..4].try_into().expect("slice length is 4"));
    let pose_id = u32::from_le_bytes(payload[4..8].try_into().expect("slice length is 4"));
    let score_kcal = f32::from_le_bytes(payload[8..12].try_into().expect("slice length is 4"));
    let atom_count = u32::from_le_bytes(payload[12..16].try_into().expect("slice length is 4"));

    let coord_count = (atom_count as usize)
        .checked_mul(3)
        .ok_or_else(|| ProtoError::InvalidPosePayload("atom_count overflow".to_string()))?;
    let expected_bytes = coord_count
        .checked_mul(4)
        .and_then(|b| b.checked_add(POSE_HEADER_SIZE))
        .ok_or_else(|| ProtoError::InvalidPosePayload("coordinate byte length overflow".to_string()))?;

    if payload.len() != expected_bytes {
        return Err(ProtoError::InvalidPosePayload(format!(
            "expected {expected_bytes} bytes for {atom_count} atoms, got {}",
            payload.len()
        )));
    }

    let mut coords = Vec::with_capacity(coord_count);
    let (chunks, remainder) = payload[POSE_HEADER_SIZE..].as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    for &chunk in chunks {
        coords.push(f32::from_le_bytes(chunk));
    }

    Ok(PosePayload {
        run_id,
        pose_id,
        score_kcal,
        coords,
    })
}

/// Encodes an indexed molecular surface mesh + SASA metadata into a 32-byte-framed [`FrameKind::MeshChunk`].
pub fn encode_mesh_chunk_frame(
    request_id: u64,
    metrics: &SurfaceSasaMetrics,
    positions: &[f32],
    normals: &[f32],
    vertex_sasa: &[f32],
    indices: &[u32],
) -> Result<Vec<u8>, ProtoError> {
    if !positions.len().is_multiple_of(3) {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "positions length {} is not divisible by 3",
            positions.len()
        )));
    }
    let vertex_count = positions.len() / 3;
    if normals.len() != vertex_count * 3 {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "normals length {} does not match {} vertices * 3",
            normals.len(),
            vertex_count
        )));
    }
    if !vertex_sasa.is_empty() && vertex_sasa.len() != vertex_count {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "vertex_sasa length {} does not match {} vertices",
            vertex_sasa.len(),
            vertex_count
        )));
    }
    if !indices.len().is_multiple_of(3) {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "indices length {} is not divisible by 3",
            indices.len()
        )));
    }

    let meta_json = serde_json::to_vec(metrics)
        .map_err(|e| ProtoError::InvalidMeshPayload(format!("failed serializing metrics: {e}")))?;
    let meta_len = meta_json.len();
    let meta_padded_len = (meta_len + 3) & !3;
    let flags = if vertex_sasa.is_empty() {
        0
    } else {
        MESH_FLAG_HAS_VERTEX_SASA
    };

    let sasa_bytes = if vertex_sasa.is_empty() {
        0
    } else {
        vertex_sasa.len() * 4
    };
    let payload_len = MESH_CHUNK_HEADER_BYTES
        + meta_padded_len
        + positions.len() * 4
        + normals.len() * 4
        + sasa_bytes
        + indices.len() * 4;

    let mut payload = Vec::with_capacity(payload_len);
    payload.extend_from_slice(&(vertex_count as u32).to_le_bytes());
    payload.extend_from_slice(&(indices.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(meta_len as u32).to_le_bytes());
    payload.extend_from_slice(&flags.to_le_bytes());
    payload.extend_from_slice(&meta_json);
    payload.resize(MESH_CHUNK_HEADER_BYTES + meta_padded_len, 0u8);

    for &v in positions {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &n in normals {
        payload.extend_from_slice(&n.to_le_bytes());
    }
    for &s in vertex_sasa {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    for &idx in indices {
        payload.extend_from_slice(&idx.to_le_bytes());
    }

    Ok(encode_frame(
        FrameKind::MeshChunk,
        request_id,
        vertex_count as u32,
        &payload,
    ))
}

/// Decodes and checksum-verifies a binary [`FrameKind::MeshChunk`] packet.
pub fn decode_mesh_chunk_frame(bytes: &[u8]) -> Result<DecodedMeshChunk, ProtoError> {
    let (header, payload) = decode_frame(bytes)?;
    if header.kind != FrameKind::MeshChunk {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "expected MeshChunk frame kind, got {:?}",
            header.kind
        )));
    }
    if payload.len() < MESH_CHUNK_HEADER_BYTES {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "mesh payload truncated: {} < {} bytes",
            payload.len(),
            MESH_CHUNK_HEADER_BYTES
        )));
    }

    let vertex_count = u32::from_le_bytes(payload[0..4].try_into().expect("4")) as usize;
    let index_count = u32::from_le_bytes(payload[4..8].try_into().expect("4")) as usize;
    let meta_len = u32::from_le_bytes(payload[8..12].try_into().expect("4")) as usize;
    let flags = u32::from_le_bytes(payload[12..16].try_into().expect("4"));
    let has_sasa = (flags & MESH_FLAG_HAS_VERTEX_SASA) != 0;

    let meta_padded_len = (meta_len + 3) & !3;
    let pos_bytes = vertex_count
        .checked_mul(12)
        .ok_or_else(|| ProtoError::InvalidMeshPayload("vertex_count overflow".to_string()))?;
    let norm_bytes = pos_bytes;
    let sasa_bytes = if has_sasa {
        vertex_count
            .checked_mul(4)
            .ok_or_else(|| ProtoError::InvalidMeshPayload("vertex_sasa overflow".to_string()))?
    } else {
        0
    };
    let idx_bytes = index_count
        .checked_mul(4)
        .ok_or_else(|| ProtoError::InvalidMeshPayload("index_count overflow".to_string()))?;

    let expected_len = MESH_CHUNK_HEADER_BYTES
        .checked_add(meta_padded_len)
        .and_then(|n| n.checked_add(pos_bytes))
        .and_then(|n| n.checked_add(norm_bytes))
        .and_then(|n| n.checked_add(sasa_bytes))
        .and_then(|n| n.checked_add(idx_bytes))
        .ok_or_else(|| ProtoError::InvalidMeshPayload("mesh payload size overflow".to_string()))?;

    if payload.len() != expected_len {
        return Err(ProtoError::InvalidMeshPayload(format!(
            "expected {expected_len} bytes, got {}",
            payload.len()
        )));
    }

    let meta_start = MESH_CHUNK_HEADER_BYTES;
    let meta_end = meta_start + meta_len;
    let metrics: SurfaceSasaMetrics = serde_json::from_slice(&payload[meta_start..meta_end])
        .map_err(|e| ProtoError::InvalidMeshPayload(format!("invalid metrics JSON: {e}")))?;

    let read_f32_vec = |slice: &[u8]| -> Vec<f32> {
        let mut out = Vec::with_capacity(slice.len() / 4);
        let (chunks, rem) = slice.as_chunks::<4>();
        debug_assert!(rem.is_empty());
        for &c in chunks {
            out.push(f32::from_le_bytes(c));
        }
        out
    };

    let pos_start = MESH_CHUNK_HEADER_BYTES + meta_padded_len;
    let norm_start = pos_start + pos_bytes;
    let sasa_start = norm_start + norm_bytes;
    let idx_start = sasa_start + sasa_bytes;

    let positions = read_f32_vec(&payload[pos_start..norm_start]);
    let normals = read_f32_vec(&payload[norm_start..sasa_start]);
    let vertex_sasa = if has_sasa {
        read_f32_vec(&payload[sasa_start..idx_start])
    } else {
        Vec::new()
    };

    let mut indices = Vec::with_capacity(index_count);
    let (idx_chunks, rem) = payload[idx_start..].as_chunks::<4>();
    debug_assert!(rem.is_empty());
    for &c in idx_chunks {
        indices.push(u32::from_le_bytes(c));
    }

    Ok(DecodedMeshChunk {
        header,
        metrics,
        positions,
        normals,
        vertex_sasa,
        indices,
    })
}

/// Encodes one trajectory frame into a 32-byte-framed [`FrameKind::TrajectoryFrame`] packet.
#[allow(clippy::too_many_arguments)]
pub fn encode_trajectory_frame(
    request_id: u64,
    frame_index: u32,
    total_frames: u32,
    step: i32,
    time_ps: f32,
    aligned_to_ref: bool,
    rmsd_angstrom: Option<f32>,
    rg_angstrom: Option<f32>,
    box_angstrom: Option<[f32; 9]>,
    coords: &[f32],
) -> Result<Vec<u8>, ProtoError> {
    if !coords.len().is_multiple_of(3) {
        return Err(ProtoError::InvalidTrajectoryPayload(format!(
            "coords length {} is not divisible by 3",
            coords.len()
        )));
    }
    let atom_count = u32::try_from(coords.len() / 3).map_err(|_| {
        ProtoError::InvalidTrajectoryPayload("atom_count exceeds u32::MAX".to_string())
    })?;
    let mut flags = 0u32;
    if box_angstrom.is_some() {
        flags |= TRAJECTORY_FLAG_HAS_BOX;
    }
    if aligned_to_ref {
        flags |= TRAJECTORY_FLAG_ALIGNED_TO_REF;
    }
    let box_bytes = if box_angstrom.is_some() { 36 } else { 0 };
    let payload_len = TRAJECTORY_FRAME_HEADER_BYTES + box_bytes + coords.len() * 4;
    let mut payload = Vec::with_capacity(payload_len);
    payload.extend_from_slice(&frame_index.to_le_bytes());
    payload.extend_from_slice(&total_frames.to_le_bytes());
    payload.extend_from_slice(&step.to_le_bytes());
    payload.extend_from_slice(&time_ps.to_le_bytes());
    payload.extend_from_slice(&atom_count.to_le_bytes());
    payload.extend_from_slice(&flags.to_le_bytes());
    payload.extend_from_slice(&rmsd_angstrom.unwrap_or(f32::NAN).to_le_bytes());
    payload.extend_from_slice(&rg_angstrom.unwrap_or(f32::NAN).to_le_bytes());
    if let Some(b) = box_angstrom {
        for v in b {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    for &c in coords {
        payload.extend_from_slice(&c.to_le_bytes());
    }

    Ok(encode_frame(
        FrameKind::TrajectoryFrame,
        request_id,
        atom_count,
        &payload,
    ))
}

/// Decodes and checksum-verifies a binary [`FrameKind::TrajectoryFrame`] packet.
pub fn decode_trajectory_frame(bytes: &[u8]) -> Result<DecodedTrajectoryFrame, ProtoError> {
    let (header, payload) = decode_frame(bytes)?;
    if header.kind != FrameKind::TrajectoryFrame {
        return Err(ProtoError::InvalidTrajectoryPayload(format!(
            "expected TrajectoryFrame frame kind, got {:?}",
            header.kind
        )));
    }
    if payload.len() < TRAJECTORY_FRAME_HEADER_BYTES {
        return Err(ProtoError::InvalidTrajectoryPayload(format!(
            "trajectory payload truncated: {} < {} bytes",
            payload.len(),
            TRAJECTORY_FRAME_HEADER_BYTES
        )));
    }

    let frame_index = u32::from_le_bytes(payload[0..4].try_into().expect("4"));
    let total_frames = u32::from_le_bytes(payload[4..8].try_into().expect("4"));
    let step = i32::from_le_bytes(payload[8..12].try_into().expect("4"));
    let time_ps = f32::from_le_bytes(payload[12..16].try_into().expect("4"));
    let atom_count = u32::from_le_bytes(payload[16..20].try_into().expect("4"));
    let flags = u32::from_le_bytes(payload[20..24].try_into().expect("4"));
    let raw_rmsd = f32::from_le_bytes(payload[24..28].try_into().expect("4"));
    let raw_rg = f32::from_le_bytes(payload[28..32].try_into().expect("4"));

    let has_box = (flags & TRAJECTORY_FLAG_HAS_BOX) != 0;
    let box_bytes = if has_box { 36usize } else { 0usize };
    let coord_count = (atom_count as usize)
        .checked_mul(3)
        .ok_or_else(|| ProtoError::InvalidTrajectoryPayload("atom_count overflow".to_string()))?;
    let expected_len = TRAJECTORY_FRAME_HEADER_BYTES
        .checked_add(box_bytes)
        .and_then(|n| n.checked_add(coord_count.checked_mul(4)?))
        .ok_or_else(|| {
            ProtoError::InvalidTrajectoryPayload("trajectory payload overflow".to_string())
        })?;
    if payload.len() != expected_len {
        return Err(ProtoError::InvalidTrajectoryPayload(format!(
            "expected {expected_len} bytes, got {}",
            payload.len()
        )));
    }

    let mut off = TRAJECTORY_FRAME_HEADER_BYTES;
    let box_angstrom = if has_box {
        let mut mat = [0.0f32; 9];
        for (i, chunk) in payload[off..off + 36].as_chunks::<4>().0.iter().enumerate() {
            mat[i] = f32::from_le_bytes(*chunk);
        }
        off += 36;
        Some(mat)
    } else {
        None
    };

    let mut coords = Vec::with_capacity(coord_count);
    let (chunks, rem) = payload[off..].as_chunks::<4>();
    debug_assert!(rem.is_empty());
    for &c in chunks {
        coords.push(f32::from_le_bytes(c));
    }

    Ok(DecodedTrajectoryFrame {
        header,
        frame_index,
        total_frames,
        step,
        time_ps,
        atom_count,
        flags,
        rmsd_angstrom: raw_rmsd.is_finite().then_some(raw_rmsd),
        rg_angstrom: raw_rg.is_finite().then_some(raw_rg),
        box_angstrom,
        coords,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{SurfaceMode, SurfaceScope};
    use crate::md::{MdAlignMode, MdAnalyzeRequest};

    #[test]
    fn fnv1a32_known_vectors() {
        assert_eq!(fnv1a32(b""), 0x811c_9dc5);
        assert_eq!(fnv1a32(b"a"), 0xe40c_292c);
        assert_eq!(fnv1a32(b"foobar"), 0xbf9c_f968);
    }

    #[test]
    fn header_exact_32_byte_little_endian_offsets() {
        let payload = b"hello-kite";
        let request_id = 0x0102_0304_0506_0708_u64;
        let element_count = 42_u32;
        let frame = encode_frame(FrameKind::TopologyBytes, request_id, element_count, payload);

        assert_eq!(frame.len(), HEADER_SIZE + payload.len());
        assert_eq!(&frame[0..4], b"KITE");
        assert_eq!(u16::from_le_bytes(frame[4..6].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(frame[6..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(frame[8..12].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(frame[12..20].try_into().unwrap()),
            request_id
        );
        assert_eq!(
            u32::from_le_bytes(frame[20..24].try_into().unwrap()),
            payload.len() as u32
        );
        assert_eq!(
            u32::from_le_bytes(frame[24..28].try_into().unwrap()),
            element_count
        );
        assert_eq!(
            u32::from_le_bytes(frame[28..32].try_into().unwrap()),
            fnv1a32(payload)
        );
        assert_eq!(&frame[32..], payload);
    }

    #[test]
    fn round_trip_all_frame_kinds() {
        for (idx, kind) in [
            FrameKind::TopologyBytes,
            FrameKind::PoseFrame,
            FrameKind::MeshChunk,
            FrameKind::BenchBlob,
            FrameKind::TrajectoryFrame,
        ]
        .into_iter()
        .enumerate()
        {
            let payload = vec![(idx as u8).wrapping_add(11); 128];
            let frame = encode_frame(kind, 99 + idx as u64, 16, &payload);
            let (header, decoded) = decode_frame(&frame).expect("frame should decode cleanly");
            assert_eq!(header.version, PROTOCOL_VERSION);
            assert_eq!(header.kind, kind);
            assert_eq!(header.flags, 0);
            assert_eq!(header.request_id, 99 + idx as u64);
            assert_eq!(header.payload_len, 128);
            assert_eq!(header.element_count, 16);
            assert_eq!(header.checksum, fnv1a32(&payload));
            assert_eq!(decoded, payload.as_slice());
        }
    }

    #[test]
    fn decode_rejects_corruption_and_invalid_headers() {
        let payload = b"integrity-check-payload";
        let mut frame = encode_frame(FrameKind::BenchBlob, 7, 1, payload);

        frame[HEADER_SIZE + 3] ^= 0xFF;
        assert!(matches!(
            decode_frame(&frame),
            Err(ProtoError::ChecksumMismatch { .. })
        ));

        frame[HEADER_SIZE + 3] ^= 0xFF;
        frame[28] ^= 0x01;
        assert!(matches!(
            decode_frame(&frame),
            Err(ProtoError::ChecksumMismatch { .. })
        ));

        frame[28] ^= 0x01;
        frame[0] = b'X';
        assert!(matches!(
            decode_frame(&frame),
            Err(ProtoError::InvalidMagic(_))
        ));

        frame[0] = b'K';
        frame[4] = 99;
        assert_eq!(decode_frame(&frame), Err(ProtoError::UnsupportedVersion(99)));

        frame[4] = 1;
        assert!(matches!(
            decode_frame(&frame[..frame.len() - 1]),
            Err(ProtoError::PayloadLengthMismatch { .. })
        ));

        assert_eq!(decode_frame(&frame[..10]), Err(ProtoError::FrameTooShort(10)));
    }

    #[test]
    fn zero_checksum_is_allowed_as_skipped() {
        let payload = b"skipped-checksum";
        let mut frame = encode_frame(FrameKind::MeshChunk, 5, 2, payload);
        frame[28..32].copy_from_slice(&0u32.to_le_bytes());

        let (header, decoded) = decode_frame(&frame).expect("zero checksum means skipped");
        assert_eq!(header.checksum, 0);
        assert_eq!(decoded, payload);
    }

    #[test]
    fn fifty_atom_pose_frame_exact_size_and_round_trip() {
        let mut coords = Vec::with_capacity(50 * 3);
        for i in 0..50 {
            coords.push(i as f32 * 0.25);
            coords.push(-(i as f32) * 0.5);
            coords.push(i as f32 * 1.125);
        }

        let pose = PosePayload {
            run_id: 77,
            pose_id: 12,
            score_kcal: -10.75,
            coords,
        };

        let frame = encode_pose_frame(1234, &pose);
        assert_eq!(frame.len(), 32 + 16 + 600);
        assert_eq!(frame.len(), 648);

        let (header, payload) = decode_frame(&frame).expect("pose frame header should decode");
        assert_eq!(header.kind, FrameKind::PoseFrame);
        assert_eq!(header.request_id, 1234);
        assert_eq!(header.element_count, 50);
        assert_eq!(header.payload_len, 16 + 600);

        let decoded_pose = decode_pose_payload(payload).expect("pose payload should decode");
        assert_eq!(decoded_pose, pose);
    }

    #[test]
    fn mesh_chunk_frame_round_trips_with_alignment_and_sasa() {
        let req = crate::analysis::MolecularSurfaceRequest {
            complex_id: "2HYY".to_string(),
            mode: SurfaceMode::Ses,
            ..Default::default()
        };
        assert_eq!(req.scope, SurfaceScope::Receptor);
        assert_eq!(req.probe_radius, 1.4);
        assert_eq!(req.resolution, 0.35);
        assert_eq!(req.smooth_passes, 6);

        let lig_req: crate::analysis::MolecularSurfaceRequest = serde_json::from_str(
            r#"{"complex_id":"2HYY","scope":"ligand","mode":"ses","resolution":0.22}"#,
        )
        .expect("ligand scope serde deserialize");
        assert_eq!(lig_req.scope, SurfaceScope::Ligand);
        assert_eq!(lig_req.mode, SurfaceMode::Ses);

        let metrics = SurfaceSasaMetrics {
            mode: SurfaceMode::Ses,
            probe_radius_angstrom: 1.4,
            grid_spacing_angstrom: 0.5,
            total_sasa_angstrom2: 8123.5,
            polar_sasa_angstrom2: 3201.25,
            apolar_sasa_angstrom2: 4922.25,
            buried_sasa_angstrom2: 642.0,
            mesh_area_angstrom2: 7980.0,
            vertex_count: 3,
            triangle_count: 1,
            min_ligand_clearance_angstrom: Some(1.12),
            clashing_ligand_atoms: 0,
            compute_ms: 42,
        };
        let pos = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let norm = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let sasa = [0.1f32, 0.5, 0.9];
        let idx = [0u32, 1, 2];

        let frame = encode_mesh_chunk_frame(77, &metrics, &pos, &norm, &sasa, &idx)
            .expect("mesh chunk encode");
        assert_eq!(frame.len() % 4, 0);
        let decoded = decode_mesh_chunk_frame(&frame).expect("mesh chunk decode");
        assert_eq!(decoded.header.kind, FrameKind::MeshChunk);
        assert_eq!(decoded.header.request_id, 77);
        assert_eq!(decoded.metrics, metrics);
        assert_eq!(decoded.positions, pos);
        assert_eq!(decoded.normals, norm);
        assert_eq!(decoded.vertex_sasa, sasa);
        assert_eq!(decoded.indices, idx);
    }

    #[test]
    fn trajectory_frame_round_trips_with_and_without_box_and_md_types() {
        let coords = vec![1.25f32, -2.5, 3.75, 10.0, 20.5, -30.25];
        let box_mat = [48.0f32, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 52.0];
        let packet_with_box = encode_trajectory_frame(
            404,
            12,
            100,
            24000,
            48.0,
            true,
            Some(1.42),
            Some(18.75),
            Some(box_mat),
            &coords,
        )
        .expect("encode trajectory with box");
        assert_eq!(packet_with_box.len() % 4, 0);
        let decoded = decode_trajectory_frame(&packet_with_box).expect("decode with box");
        assert_eq!(decoded.header.kind, FrameKind::TrajectoryFrame);
        assert_eq!(decoded.header.request_id, 404);
        assert_eq!(decoded.frame_index, 12);
        assert_eq!(decoded.total_frames, 100);
        assert_eq!(decoded.step, 24000);
        assert_eq!(decoded.time_ps, 48.0);
        assert_eq!(decoded.atom_count, 2);
        assert_eq!(
            decoded.flags,
            TRAJECTORY_FLAG_HAS_BOX | TRAJECTORY_FLAG_ALIGNED_TO_REF
        );
        assert_eq!(decoded.rmsd_angstrom, Some(1.42));
        assert_eq!(decoded.rg_angstrom, Some(18.75));
        assert_eq!(decoded.box_angstrom, Some(box_mat));
        assert_eq!(decoded.coords, coords);

        let packet_no_box =
            encode_trajectory_frame(405, 0, 10, 0, 0.0, false, None, None, None, &coords)
                .expect("encode trajectory without box");
        let decoded_no_box = decode_trajectory_frame(&packet_no_box).expect("decode no box");
        assert_eq!(decoded_no_box.flags, 0);
        assert_eq!(decoded_no_box.rmsd_angstrom, None);
        assert_eq!(decoded_no_box.rg_angstrom, None);
        assert_eq!(decoded_no_box.box_angstrom, None);
        assert_eq!(decoded_no_box.coords, coords);

        let req = MdAnalyzeRequest {
            session_id: "md_001".to_string(),
            ..Default::default()
        };
        let req_json = serde_json::to_string(&req).unwrap();
        let req_rt: MdAnalyzeRequest = serde_json::from_str(&req_json).unwrap();
        assert_eq!(req_rt.align_mode, MdAlignMode::Ca);
        assert_eq!(req_rt.stride, 1);
        assert!(req_rt.compute_sasa);
    }
}
