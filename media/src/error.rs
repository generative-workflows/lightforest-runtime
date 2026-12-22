use std::io;

#[cfg(feature = "ffmpeg")]
use crate::ffmpeg;

/// Categories callers can match independently of the underlying codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    InvalidInput,
    InvalidData,
    Unsupported,
    OutOfRange,
    OutOfMemory,
    Io(io::ErrorKind),
    Other,
}

#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct Error(Repr);

#[derive(Debug, thiserror::Error)]
enum Repr {
    #[error("{0}")]
    Io(#[source] io::Error),
    #[cfg(feature = "ffmpeg")]
    #[error("{0}")]
    Native(#[source] ffmpeg::Failure),
    #[error("{1}")]
    Message(ErrorKind, &'static str),
}

impl Error {
    pub fn kind(&self) -> ErrorKind {
        match &self.0 {
            Repr::Io(err) => ErrorKind::Io(err.kind()),
            #[cfg(feature = "ffmpeg")]
            Repr::Native(err) => err.kind(),
            Repr::Message(kind, _) => *kind,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self(Repr::Io(error))
    }
}

pub fn invalid_input(reason: &'static str) -> Error {
    Error(Repr::Message(ErrorKind::InvalidInput, reason))
}

#[cfg(feature = "ffmpeg")]
pub const OUT_OF_MEMORY: Error = Error(Repr::Message(
    ErrorKind::OutOfMemory,
    "could not allocate a media resource",
));
#[cfg(feature = "ffmpeg")]
pub const OUT_OF_RANGE: Error = Error(Repr::Message(
    ErrorKind::OutOfRange,
    "position or interval out of range",
));

#[cfg(feature = "ffmpeg")]
pub fn invalid_data(reason: &'static str) -> Error {
    Error(Repr::Message(ErrorKind::InvalidData, reason))
}

#[cfg(feature = "ffmpeg")]
pub fn unsupported(reason: &'static str) -> Error {
    Error(Repr::Message(ErrorKind::Unsupported, reason))
}

#[cfg(feature = "ffmpeg")]
pub fn native(source: ffmpeg::Failure) -> Error {
    Error(Repr::Native(source))
}
