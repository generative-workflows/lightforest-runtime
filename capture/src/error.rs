use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error, Clone)]
pub enum Error {
    #[error("audio overrun during read")]
    Overrun,
    #[error("unsupported capture format")]
    UnsupportedFormat,
    #[error("capture failed: {0}")]
    Device(String),
    #[error("capture stream closed")]
    Closed,
    #[error("invalid capture buffer size")]
    InvalidSize,
}

impl Error {
    pub fn device(error: impl std::fmt::Display) -> Self {
        Self::Device(error.to_string())
    }
}
