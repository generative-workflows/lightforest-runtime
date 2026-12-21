use std::io;

use crate::ffmpeg;

/// A category callers can match without depending on a specific codec library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument or a sequence of operations was invalid.
    InvalidInput,
    /// The encoded or decoded media was malformed.
    InvalidData,
    /// A required format, track, or codec is unavailable.
    Unsupported,
    /// A position or interval fell outside the recording or representable range.
    OutOfRange,
    OutOfMemory,
    Io(io::ErrorKind),
    Other,
}

/// An error while opening, processing, or writing media.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct Error(Repr);

#[derive(Debug, thiserror::Error)]
enum Repr {
    #[error("{0}")]
    Io(#[source] io::Error),
    #[error("{0}")]
    Native(#[source] ffmpeg::Failure),
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("{0}")]
    InvalidData(&'static str),
    #[error("unsupported {0}")]
    Unsupported(&'static str),
    #[error("position or interval out of range")]
    OutOfRange,
    #[error("could not allocate a media resource")]
    OutOfMemory,
}

impl Error {
    pub fn kind(&self) -> ErrorKind {
        match &self.0 {
            Repr::Io(err) => ErrorKind::Io(err.kind()),
            Repr::Native(err) => err.kind(),
            Repr::InvalidInput(_) => ErrorKind::InvalidInput,
            Repr::InvalidData(_) => ErrorKind::InvalidData,
            Repr::Unsupported(_) => ErrorKind::Unsupported,
            Repr::OutOfRange => ErrorKind::OutOfRange,
            Repr::OutOfMemory => ErrorKind::OutOfMemory,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self(Repr::Io(error))
    }
}

pub const OUT_OF_MEMORY: Error = Error(Repr::OutOfMemory);
pub const OUT_OF_RANGE: Error = Error(Repr::OutOfRange);

pub fn invalid_input(reason: &'static str) -> Error {
    Error(Repr::InvalidInput(reason))
}

pub fn invalid_data(reason: &'static str) -> Error {
    Error(Repr::InvalidData(reason))
}

pub fn unsupported(feature: &'static str) -> Error {
    Error(Repr::Unsupported(feature))
}

pub fn native(source: ffmpeg::Failure) -> Error {
    Error(Repr::Native(source))
}
