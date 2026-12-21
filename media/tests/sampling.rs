use std::io;

use lightforest_media::{
    Error, ErrorKind, Image, ImageFormat, RationalTime, VideoFrame, sample_frames,
};

fn ms(n: i64) -> RationalTime {
    RationalTime::from_millis(n)
}

fn frame(timestamp: i64) -> VideoFrame {
    VideoFrame {
        image: Image::new(2, 2, ImageFormat::SRGB8).unwrap(),
        timestamp: ms(timestamp),
        duration: Some(ms(40)),
    }
}

#[test]
fn samples_an_ordered_sequence_once_and_keeps_request_order() {
    let mut frames = [0, 40, 160, 200].into_iter().map(|t| Ok(frame(t)));
    let samples = sample_frames(&mut frames, &[ms(160), ms(55), ms(150), ms(0)]).unwrap();
    let times: Vec<_> = samples.iter().map(|f| f.timestamp).collect();
    assert_eq!(times, [ms(160), ms(40), ms(40), ms(0)]);
    assert_eq!(frames.next().unwrap().unwrap().timestamp, ms(200));
    let pixels = |f: &VideoFrame| f.image.plane(0).unwrap().row(0).unwrap().as_ptr();
    assert_eq!(pixels(&samples[1]), pixels(&samples[2]));
}

#[test]
fn empty_requests_do_not_pull_frames_and_errors_propagate() {
    let mut frames = [
        Ok(frame(0)),
        Err(Error::from(io::Error::from(io::ErrorKind::UnexpectedEof))),
    ]
    .into_iter();
    assert!(sample_frames(&mut frames, &[]).unwrap().is_empty());
    assert_eq!(sample_frames(&mut frames, &[ms(0)]).unwrap().len(), 1);
    assert!(matches!(
        sample_frames(frames, &[ms(40)]),
        Err(e) if e.kind()==ErrorKind::Io(io::ErrorKind::UnexpectedEof)
    ));
}

#[test]
fn respects_both_ends_of_the_timeline() {
    assert!(matches!(
        sample_frames([Ok(frame(30))], &[ms(29)]),
        Err(e) if e.kind()==ErrorKind::OutOfRange
    ));
    assert!(matches!(
        sample_frames([Ok(frame(30))], &[ms(70)]),
        Err(e) if e.kind()==ErrorKind::OutOfRange
    ));
}
