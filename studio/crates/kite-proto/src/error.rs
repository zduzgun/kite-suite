use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::frame::{HEADER_SIZE, MAGIC};

/// Machine-readable error codes shared across core, daemon, Tauri IPC, and UI bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum KiteErrorCode {
    InvalidComplexId,
    ComplexNotFound,
    NoLigandAtoms,
    InvalidGridBox,
    InvalidDockingConfig,
    NoSearchEnginesSelected,
    UnavailableKiteBinary,
    ExternalBinaryFailed,
    UnsupportedComputeDevice,
    InvalidLigandCoords,
    IoError,
    ParseError,
    InternalError,
    UnsupportedFormat,
    EmptyLigandLibrary,
    LigandNotFound,
    BatchNotFound,
    BatchCancelled,
    InvalidMeasurement,
    InvalidSuperpose,
    MdSessionNotFound,
    InvalidMdInput,
    RequiresLiveWindow,
    AccessDenied,
    SessionLost,
    RevisionConflict,
    InvalidProjectArchive,
    ProjectIntegrityFailed,
    ApprovalRequired,
    ApprovalDenied,
    ApprovalExpired,
    PolicyDenied,
    CampaignEmptyTarget,
    CampaignApoBlindUnconfirmed,
    CampaignUnresolvedSet,
}

impl KiteErrorCode {
    /// Returns the canonical screaming-snake-case string representation.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidComplexId => "INVALID_COMPLEX_ID",
            Self::ComplexNotFound => "COMPLEX_NOT_FOUND",
            Self::NoLigandAtoms => "NO_LIGAND_ATOMS",
            Self::InvalidGridBox => "INVALID_GRID_BOX",
            Self::InvalidDockingConfig => "INVALID_DOCKING_CONFIG",
            Self::NoSearchEnginesSelected => "NO_SEARCH_ENGINES_SELECTED",
            Self::UnavailableKiteBinary => "UNAVAILABLE_KITE_BINARY",
            Self::ExternalBinaryFailed => "EXTERNAL_BINARY_FAILED",
            Self::UnsupportedComputeDevice => "UNSUPPORTED_COMPUTE_DEVICE",
            Self::InvalidLigandCoords => "INVALID_LIGAND_COORDS",
            Self::IoError => "IO_ERROR",
            Self::ParseError => "PARSE_ERROR",
            Self::InternalError => "INTERNAL_ERROR",
            Self::UnsupportedFormat => "UNSUPPORTED_FORMAT",
            Self::EmptyLigandLibrary => "EMPTY_LIGAND_LIBRARY",
            Self::LigandNotFound => "LIGAND_NOT_FOUND",
            Self::BatchNotFound => "BATCH_NOT_FOUND",
            Self::BatchCancelled => "BATCH_CANCELLED",
            Self::InvalidMeasurement => "INVALID_MEASUREMENT",
            Self::InvalidSuperpose => "INVALID_SUPERPOSE",
            Self::MdSessionNotFound => "MD_SESSION_NOT_FOUND",
            Self::InvalidMdInput => "INVALID_MD_INPUT",
            Self::RequiresLiveWindow => "REQUIRES_LIVE_WINDOW",
            Self::AccessDenied => "ACCESS_DENIED",
            Self::SessionLost => "SESSION_LOST",
            Self::RevisionConflict => "REVISION_CONFLICT",
            Self::InvalidProjectArchive => "INVALID_PROJECT_ARCHIVE",
            Self::ProjectIntegrityFailed => "PROJECT_INTEGRITY_FAILED",
            Self::ApprovalRequired => "APPROVAL_REQUIRED",
            Self::ApprovalDenied => "APPROVAL_DENIED",
            Self::ApprovalExpired => "APPROVAL_EXPIRED",
            Self::PolicyDenied => "POLICY_DENIED",
            Self::CampaignEmptyTarget => "CAMPAIGN_EMPTY_TARGET",
            Self::CampaignApoBlindUnconfirmed => "CAMPAIGN_APO_BLIND_UNCONFIRMED",
            Self::CampaignUnresolvedSet => "CAMPAIGN_UNRESOLVED_SET",
        }
    }
}

impl std::fmt::Display for KiteErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured error payload returned by backend commands and HTTP endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredError {
    pub code: KiteErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl std::fmt::Display for StructuredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for StructuredError {}

/// Errors produced when decoding or validating `KITE` binary protocol frames.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtoError {
    #[error("frame buffer too short: expected at least {HEADER_SIZE} bytes, got {0}")]
    FrameTooShort(usize),

    #[error("invalid frame magic: expected {MAGIC:?}, got {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u16),

    #[error("unknown frame kind discriminant: {0}")]
    UnknownFrameKind(u16),

    #[error("payload length overflow: {0}")]
    PayloadLengthOverflow(u32),

    #[error("frame length mismatch: expected {expected} bytes, got {actual} bytes")]
    PayloadLengthMismatch { expected: usize, actual: usize },

    #[error("payload FNV-1a checksum mismatch: header={expected:#010x}, computed={actual:#010x}")]
    ChecksumMismatch { expected: u32, actual: u32 },

    #[error("invalid pose payload: {0}")]
    InvalidPosePayload(String),

    #[error("invalid mesh payload: {0}")]
    InvalidMeshPayload(String),

    #[error("invalid trajectory payload: {0}")]
    InvalidTrajectoryPayload(String),
}

#[cfg(test)]
mod tests {
    use super::KiteErrorCode;

    #[test]
    fn policy_and_approval_error_codes_round_trip_serde() {
        for (code, expected) in [
            (KiteErrorCode::ApprovalRequired, "APPROVAL_REQUIRED"),
            (KiteErrorCode::ApprovalDenied, "APPROVAL_DENIED"),
            (KiteErrorCode::ApprovalExpired, "APPROVAL_EXPIRED"),
            (KiteErrorCode::PolicyDenied, "POLICY_DENIED"),
        ] {
            assert_eq!(code.as_str(), expected);
            let encoded = serde_json::to_string(&code).expect("serialize error code");
            assert_eq!(encoded, format!("\"{expected}\""));
            let decoded: KiteErrorCode =
                serde_json::from_str(&encoded).expect("deserialize error code");
            assert_eq!(decoded, code);
        }
    }
}
