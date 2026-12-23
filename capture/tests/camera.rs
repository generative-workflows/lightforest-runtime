use futures_lite::future::{block_on, poll_once};
use lightforest_capture::{BufferedVideoStream, Error, VideoFormat, VideoRequest, VideoStream};
use lightforest_media::{ColorInfo, Image, ImageBuffer};
use std::time::Instant;

#[test]
fn exact_requests_must_match_one_available_mode() {
    let hd = VideoFormat {
        width: 1280,
        height: 720,
        fps: 60,
    };
    let full = VideoFormat {
        width: 1920,
        height: 1080,
        fps: 30,
    };
    let formats = [hd, full];
    assert_eq!(
        VideoRequest::default().select(&formats, full).unwrap(),
        full
    );
    let mut request = VideoRequest {
        fps: Some(60),
        ..Default::default()
    };
    assert_eq!(request.select(&formats, full).unwrap(), hd);
    request.width = Some(1920);
    assert!(request.select(&formats, full).is_err());
}

fn image() -> Image {
    Image::Gray8(ImageBuffer::new(1, 1, vec![1], ColorInfo::UNKNOWN).unwrap())
}

#[test]
fn producer_keeps_only_newest_frames_while_reader_is_busy() {
    let (mut input, stream) = VideoStream::channel(VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    })
    .unwrap();
    let mut stream: BufferedVideoStream = stream.buffered(2).unwrap();
    assert!(stream.try_read().unwrap().is_none());
    std::thread::spawn(move || {
        for _ in 0..4 {
            input.push(image(), Instant::now()).unwrap();
        }
        input
    })
    .join()
    .unwrap();
    assert_eq!(block_on(stream.read()).unwrap().sequence, 3);
    assert_eq!(block_on(stream.read_latest()).unwrap().sequence, 4);
    assert!(block_on(stream.read()).is_err());
}

#[test]
fn buffering_discards_the_raw_frame_and_keeps_the_capture_sequence() {
    let format = VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    };
    let (mut input, stream) = VideoStream::channel(format).unwrap();
    input.push(image(), Instant::now()).unwrap();
    let mut frames = stream.buffered(2).unwrap();
    assert_eq!(frames.format(), format);
    assert!(frames.try_read().unwrap().is_none());
    input.push(image(), Instant::now()).unwrap();
    assert_eq!(frames.try_read().unwrap().unwrap().sequence, 2);
}

#[test]
fn cancelling_a_read_consumes_nothing_and_closing_wakes_waiters() {
    block_on(async {
        let (mut input, stream) = VideoStream::channel(VideoFormat {
            width: 1,
            height: 1,
            fps: 30,
        })
        .unwrap();
        let mut stream: BufferedVideoStream = stream.buffered(2).unwrap();
        assert!(poll_once(stream.read()).await.is_none());
        for _ in 0..3 {
            input.push(image(), Instant::now()).unwrap();
        }
        assert_eq!(stream.read_latest().await.unwrap().sequence, 3);
        let close = stream.close_handle();
        let mut pending = Box::pin(stream.read());
        assert!(poll_once(&mut pending).await.is_none());
        close.close();
        assert!(pending.await.is_err());
        assert!(input.push(image(), Instant::now()).is_err());
    });
}

#[test]
fn unbuffered_frames_must_match_the_announced_format() {
    let (mut input, mut stream) = VideoStream::channel(VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    })
    .unwrap();
    let wrong = Image::Gray8(ImageBuffer::new(2, 1, vec![1, 2], ColorInfo::UNKNOWN).unwrap());
    assert!(input.push(wrong, Instant::now()).is_err());
    for _ in 0..3 {
        input.push(image(), Instant::now()).unwrap();
    }
    assert_eq!(stream.try_read().unwrap().unwrap().sequence, 3);
    assert!(stream.try_read().unwrap().is_none());
}

#[test]
fn disconnection_preserves_queued_frames_and_ends_input() {
    let (mut input, mut stream) = VideoStream::channel(VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    })
    .unwrap();
    input.push(image(), Instant::now()).unwrap();
    input.fail(Error::Device("disconnected".into()));
    assert!(input.push(image(), Instant::now()).is_err());
    assert_eq!(block_on(stream.read()).unwrap().sequence, 1);
    assert!(
        block_on(stream.read())
            .unwrap_err()
            .to_string()
            .contains("disconnected")
    );
}
