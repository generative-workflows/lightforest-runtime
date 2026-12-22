#![cfg(feature = "ffmpeg")]
use std::error::Error as _;
use std::io::{self, Cursor};

use lightforest_media::{AudioReader, Error, ErrorKind, image};

#[test]
fn malformed_media_retains_native_diagnostics() {
    let err = image::decode(Cursor::new(b"not an image")).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
    assert!(err.source().is_some());
    assert!(err.to_string().contains("open input"));
}

#[test]
fn io_errors_preserve_the_cause() {
    let err = Error::from(io::Error::new(
        io::ErrorKind::PermissionDenied,
        "read denied",
    ));
    assert_eq!(err.kind(), ErrorKind::Io(io::ErrorKind::PermissionDenied));
    let cause = err.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(cause.to_string(), "read denied");
}

#[test]
fn probing_preserves_file_read_errors() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let write_only = std::fs::File::options()
        .write(true)
        .open(file.path())
        .unwrap();
    let err = image::decode(write_only).err().unwrap();
    let cause = err.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(err.kind(), ErrorKind::Io(cause.kind()));
}

#[test]
fn a_missing_required_track_is_unsupported() {
    let file = Cursor::new(b"P6\n1 1\n255\n123");
    let err = AudioReader::new(file).err().unwrap();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
}
