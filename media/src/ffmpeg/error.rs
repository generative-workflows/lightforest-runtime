use std::ffi::CStr;
use std::{fmt, io};

use ffmpeg_sys_next as sys;

use crate::{Error, ErrorKind, error};

#[derive(Debug)]
pub struct Failure {
    operation: &'static str,
    code: i32,
}

impl Failure {
    pub fn kind(&self) -> ErrorKind {
        match self.code {
            sys::AVERROR_INVALIDDATA | sys::AVERROR_EOF => ErrorKind::InvalidData,
            sys::AVERROR_DECODER_NOT_FOUND
            | sys::AVERROR_ENCODER_NOT_FOUND
            | sys::AVERROR_DEMUXER_NOT_FOUND
            | sys::AVERROR_MUXER_NOT_FOUND
            | sys::AVERROR_STREAM_NOT_FOUND
            | sys::AVERROR_PROTOCOL_NOT_FOUND
            | sys::AVERROR_PATCHWELCOME => ErrorKind::Unsupported,
            n if n == sys::AVERROR(libc::ENOMEM) => ErrorKind::OutOfMemory,
            n if n == sys::AVERROR(libc::EINVAL) => ErrorKind::InvalidInput,
            n if n == sys::AVERROR(libc::ENOSYS) => ErrorKind::Unsupported,
            n if n == sys::AVERROR(libc::ERANGE) => ErrorKind::OutOfRange,
            n if n == sys::AVERROR(libc::EIO)
                || n == sys::AVERROR(libc::EACCES)
                || n == sys::AVERROR(libc::ENOSPC) =>
            {
                ErrorKind::Io(io::Error::from_raw_os_error(sys::AVUNERROR(n)).kind())
            }
            _ => ErrorKind::Other,
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0; 128];
        // SAFETY: The array is writable and has a spare terminating zero.
        let message = unsafe {
            sys::av_strerror(self.code, buf.as_mut_ptr(), buf.len() - 1);
            CStr::from_ptr(buf.as_ptr()).to_string_lossy()
        };
        write!(
            f,
            "could not {} ({message}, FFmpeg {})",
            self.operation, self.code
        )
    }
}

impl std::error::Error for Failure {}

pub fn check(operation: &'static str, code: i32) -> Result<i32, Error> {
    if code >= 0 {
        Ok(code)
    } else {
        Err(error::native(Failure { operation, code }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_native_errors_without_losing_diagnostics() {
        for (code, expected) in [
            (sys::AVERROR_INVALIDDATA, ErrorKind::InvalidData),
            (sys::AVERROR_DECODER_NOT_FOUND, ErrorKind::Unsupported),
            (sys::AVERROR(libc::ENOMEM), ErrorKind::OutOfMemory),
            (sys::AVERROR(libc::EINVAL), ErrorKind::InvalidInput),
            (sys::AVERROR_BUG, ErrorKind::Other),
        ] {
            let err = check("decode video", code).unwrap_err();
            assert_eq!(err.kind(), expected);
            assert!(err.to_string().contains(&code.to_string()));
            assert!(err.to_string().contains("decode video"));
        }
    }
}
