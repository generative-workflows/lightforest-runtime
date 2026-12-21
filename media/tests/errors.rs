use std::error::Error as _;
use std::io::{self, Write};

use lightforest_media::{
    AudioFile, Error, ErrorKind, Image, ImageFormat, InvalidTimeline, RationalTime, Rect,
    VideoBuffer, VideoFrame,
};

#[test]
fn timeline_validation_has_a_dedicated_error() {
    let make_frame = |n| VideoFrame {
        image: Image::new(2, 2, ImageFormat::SRGB8).unwrap(),
        timestamp: RationalTime::from_millis(n),
        duration: None,
    };
    for times in [vec![], vec![1], vec![0, 2, 1], vec![0, 0], vec![0, 3]] {
        let frames = times.into_iter().map(make_frame).collect();
        let result: Result<VideoBuffer, InvalidTimeline> =
            VideoBuffer::new(frames, RationalTime::from_millis(3));
        assert!(result.is_err());
    }
    assert!(VideoBuffer::new(Vec::new(), RationalTime::ZERO).is_ok());
}

#[test]
fn invalid_arguments_are_distinct_from_bad_media() {
    let image = Image::new(8, 8, ImageFormat::SRGB8).unwrap();
    let outside = Rect {
        x: 7,
        y: 0,
        width: 2,
        height: 8,
    };
    let err = image.crop(outside).err().unwrap();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"this is not an image").unwrap();
    let err = Image::open(file).err().unwrap();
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
    let err = Image::open(write_only).err().unwrap();
    let cause = err.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(err.kind(), ErrorKind::Io(cause.kind()));
}

#[test]
fn a_missing_required_track_is_unsupported() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"P6\n1 1\n255\n123").unwrap();
    let err = AudioFile::open(file).err().unwrap();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
}
