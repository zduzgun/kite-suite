use kite_proto::ProtoError;
use thiserror::Error;

/// Errors returned by pure-Rust MD topology/trajectory parsing and analysis.
#[derive(Debug, Error)]
pub enum MdError {
    #[error("MD session {0:?} not found")]
    SessionNotFound(String),

    #[error("invalid MD input: {0}")]
    InvalidInput(String),

    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("protocol framing error: {0}")]
    Proto(#[from] ProtoError),
}
